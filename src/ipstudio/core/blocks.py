"""Block processing: run neighbourhood operations on images of any size in bounded memory.

The image is split into a grid of *core* blocks. Each block is read together with a *halo*
(margin) of ``halo`` pixels on every side, the operation runs on the enlarged block, and only
the core is kept. When the halo is at least the operation's *reach* (how far a pixel's output
depends on its neighbours), every output pixel sees exactly the neighbourhood it would see in a
whole-image run, so the blocked result is identical to processing the full image at once.

At the image border the halo is clipped instead of padded: the operation then pads the image
edge itself, exactly as it would for a whole-image run. Operations must therefore be *local*
(finite reach) and use the same edge handling whatever their input size. Whole-image
operations (global histograms, PCA statistics) use two passes instead: accumulate statistics
block by block (:mod:`ipstudio.core.statistics`), then apply them block by block.

Nothing here performs I/O. Sources and sinks for raster files live in
:mod:`ipstudio.io.block_io`; :func:`process_array` runs the same machinery on an in-memory array,
which is how blocked and whole-image results are compared in tests.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ipstudio.core.memory import configure_allocator
from ipstudio.core.validation import ensure_image, ensure_positive_int

__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "ArraySink",
    "ArraySource",
    "Block",
    "BlockOperation",
    "BlockReport",
    "BlockSink",
    "BlockSource",
    "MemoryModel",
    "TeeSink",
    "block_grid",
    "default_workers",
    "process_array",
    "process_blocks",
    "run_blocks",
]

#: Matches the 2048 x 2048 internal tiling of the SPOT and Pleiades JPEG 2000 products.
DEFAULT_BLOCK_SIZE = 2048

#: ``(row_off, col_off, height, width)`` in pixels.
Window = tuple[int, int, int, int]


@dataclass(frozen=True)
class Block:
    """One core block and the halo actually available around it.

    Attributes
    ----------
    row, col : int
        Upper-left corner of the core region in image coordinates.
    height, width : int
        Size of the core region.
    top, left, bottom, right : int
        Halo widths on each side (smaller than requested at the image border).
    """

    row: int
    col: int
    height: int
    width: int
    top: int
    left: int
    bottom: int
    right: int

    @property
    def core_window(self) -> Window:
        """``(row, col, height, width)`` of the core region in the image."""
        return (self.row, self.col, self.height, self.width)

    @property
    def read_window(self) -> Window:
        """``(row, col, height, width)`` of core plus halo in the image."""
        return (
            self.row - self.top,
            self.col - self.left,
            self.height + self.top + self.bottom,
            self.width + self.left + self.right,
        )

    @property
    def core_in_read(self) -> tuple[slice, slice]:
        """Slices that extract the core from an array covering :attr:`read_window`."""
        return (
            slice(self.top, self.top + self.height),
            slice(self.left, self.left + self.width),
        )


def block_grid(
    height: int, width: int, block_size: int = DEFAULT_BLOCK_SIZE, halo: int = 0
) -> list[Block]:
    """Split an image into row-major core blocks with clipped halos.

    Parameters
    ----------
    height, width : int
        Image size in pixels.
    block_size : int
        Core block side length (the last row and column of blocks may be smaller).
    halo : int
        Requested margin on each side; clipped at the image border.

    Returns
    -------
    list of Block
        Blocks whose core regions tile the image exactly once.
    """
    ensure_positive_int(height, "height")
    ensure_positive_int(width, "width")
    ensure_positive_int(block_size, "block_size")
    if halo < 0:
        raise ValueError(f"halo must be >= 0; got {halo}.")
    blocks = []
    for row in range(0, height, block_size):
        h = min(block_size, height - row)
        for col in range(0, width, block_size):
            w = min(block_size, width - col)
            blocks.append(
                Block(
                    row=row,
                    col=col,
                    height=h,
                    width=w,
                    top=min(halo, row),
                    left=min(halo, col),
                    bottom=min(halo, height - row - h),
                    right=min(halo, width - col - w),
                )
            )
    return blocks


@dataclass(frozen=True)
class MemoryModel:
    r"""Peak working memory of an operation, in bytes, as a function of its input size.

    .. math::

        \text{peak} = m \left[ b_{band} B\, HW + b_{work} (H + 2p)(W + 2p) + b_{extra} HW \right]

    ``b_band`` covers per-band arrays held for the whole call (typically the float64 output),
    ``b_work`` the single-band working set on the padded grid (for FFT filters: padded copy,
    half spectrum, inverse transform), ``b_extra`` other full-size buffers, ``p`` the internal
    padding and ``m`` a safety margin. Coefficients come from measurements (``tracemalloc``)
    and tests check that the estimate never falls below the measured peak.
    """

    per_band: float = 8.0
    work: float = 32.0
    extra: float = 0.0
    pad: int = 0
    margin: float = 1.25

    def peak_bytes(self, height: int, width: int, bands: int) -> float:
        """Estimated peak bytes for an input of ``height x width x bands``."""
        pixels = height * width
        padded = (height + 2 * self.pad) * (width + 2 * self.pad)
        return self.margin * (
            self.per_band * bands * pixels + self.work * padded + self.extra * pixels
        )


@dataclass(frozen=True)
class BlockOperation:
    """A local image operation that can be run block by block.

    Attributes
    ----------
    func : callable
        Maps an ``(h, w)`` or ``(h, w, b)`` float array to an array with the same ``(h, w)``.
        It must handle image edges itself (for example by reflect padding) and must not depend
        on the input size other than through its edges.
    halo : int
        Reach of the operation in pixels: the output at a pixel may depend on inputs up to
        ``halo`` pixels away. Use 0 for per-pixel operations.
    name : str
        Label for logs and reports.
    memory : MemoryModel
        Peak-memory model used to plan whole-image versus blocked execution.
    positional : bool
        ``func`` also needs to know where its input lies in the image (for example to evaluate
        a fitted pattern in absolute coordinates); it is then called as
        ``func(data, window)`` with the ``(row, col, height, width)`` window that was read.
    """

    func: Callable[..., np.ndarray]
    halo: int
    name: str = "operation"
    memory: MemoryModel = field(default_factory=MemoryModel)
    positional: bool = False

    def __post_init__(self) -> None:
        if int(self.halo) != self.halo or self.halo < 0:
            raise ValueError(f"halo must be a non-negative integer; got {self.halo}.")

    def run(self, data: np.ndarray, window: Window) -> np.ndarray:
        """Apply the operation to ``data`` read from ``window`` of the image."""
        return np.asarray(self.func(data, window) if self.positional else self.func(data))


class BlockSource(Protocol):
    """Anything that can serve windows of an image."""

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)`` of the image."""
        ...

    def read(self, window: Window) -> np.ndarray:
        """Return the pixels of ``window`` as ``float64``, ``(h, w)`` or ``(h, w, b)``."""
        ...


class BlockSink(Protocol):
    """Anything that can receive output windows."""

    def write(self, window: Window, data: np.ndarray) -> None:
        """Store ``data`` at ``window``. Called from one thread at a time."""
        ...


@dataclass
class BlockReport:
    """Summary of a blocked run."""

    operation: str
    blocks: int
    block_size: int
    halo: int
    workers: int
    seconds: float
    pixels: int
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def megapixels_per_second(self) -> float:
        """Throughput in core megapixels per second."""
        return self.pixels / 1e6 / self.seconds if self.seconds > 0 else math.inf


def default_workers() -> int:
    """Worker threads: half the logical CPUs (FFT and filters saturate memory bandwidth)."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def run_blocks(
    blocks: Iterable[Block],
    task: Callable[[Block], np.ndarray],
    consume: Callable[[Block, np.ndarray], None],
    *,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Run ``task`` on every block in a thread pool and pass results to ``consume`` in order.

    At most ``2 * workers`` blocks are in flight, which bounds memory to a few blocks
    regardless of image size. ``consume`` always runs in the calling thread, so sinks and
    accumulators need no locking.

    Returns
    -------
    int
        Number of blocks processed.
    """
    configure_allocator()  # bounded resident memory with many threads (see core.memory)
    blocks = list(blocks)
    total = len(blocks)
    if workers <= 1:
        for index, block in enumerate(blocks, start=1):
            consume(block, task(block))
            if progress:
                progress(index, total)
        return total

    max_in_flight = 2 * workers
    done = 0
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ipstudio-block") as pool:
        pending: list[tuple[Block, Future[np.ndarray]]] = []
        iterator: Iterator[Block] = iter(blocks)
        for block in iterator:
            pending.append((block, pool.submit(task, block)))
            if len(pending) >= max_in_flight:
                done = _drain_one(pending, consume, done, total, progress)
        while pending:
            done = _drain_one(pending, consume, done, total, progress)
    return total


def process_blocks(
    source: BlockSource,
    operation: BlockOperation,
    sink: BlockSink,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    workers: int = 1,
    nodata: float | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> BlockReport:
    """Apply ``operation`` to every block of ``source`` and write the cores to ``sink``.

    Parameters
    ----------
    source, sink : BlockSource, BlockSink
        Input and output (see :mod:`ipstudio.io.block_io` for raster files).
    operation : BlockOperation
        Local operation with its reach.
    block_size : int
        Core block size in pixels.
    workers : int
        Threads running the operation in parallel.
    nodata : float, optional
        Input pixels where every band equals ``nodata`` are written as ``nodata`` in the output.
    progress : callable, optional
        Called as ``progress(done, total)`` after each block.

    Returns
    -------
    BlockReport
        Timing and size summary.
    """
    height, width = source.shape
    blocks = block_grid(height, width, block_size, int(operation.halo))

    def task(block: Block) -> np.ndarray:
        data = source.read(block.read_window)
        result = operation.run(data, block.read_window)
        if result.shape[:2] != data.shape[:2]:
            raise ValueError(
                f"{operation.name} changed the block size from {data.shape[:2]} to "
                f"{result.shape[:2]}; block operations must preserve height and width."
            )
        rows, cols = block.core_in_read
        core = result[rows, cols]
        if nodata is not None:
            invalid = _nodata_mask(data[rows, cols], nodata)
            if invalid.any():
                core = core.copy()
                core[invalid] = nodata
        return core

    start = time.perf_counter()
    count = run_blocks(
        blocks,
        task,
        lambda block, core: sink.write(block.core_window, core),
        workers=workers,
        progress=progress,
    )
    return BlockReport(
        operation=operation.name,
        blocks=count,
        block_size=block_size,
        halo=int(operation.halo),
        workers=workers,
        seconds=time.perf_counter() - start,
        pixels=height * width,
    )


def process_array(
    image: np.ndarray,
    operation: BlockOperation,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    workers: int = 1,
    nodata: float | None = None,
) -> np.ndarray:
    """Blocked processing of an in-memory array (same machinery as for raster files)."""
    ensure_image(image)
    source = ArraySource(np.asarray(image))
    sink = ArraySink(*source.shape)
    process_blocks(source, operation, sink, block_size=block_size, workers=workers, nodata=nodata)
    return sink.result


def _drain_one(
    pending: list[tuple[Block, Future[np.ndarray]]],
    consume: Callable[[Block, np.ndarray], None],
    done: int,
    total: int,
    progress: Callable[[int, int], None] | None,
) -> int:
    block, future = pending.pop(0)
    consume(block, future.result())
    done += 1
    if progress:
        progress(done, total)
    return done


def _nodata_mask(data: np.ndarray, nodata: float) -> np.ndarray:
    return data == nodata if data.ndim == 2 else np.all(data == nodata, axis=2)


class ArraySource:
    """Serve windows of an in-memory array (views; no copy)."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array
        self.n_bands = 1 if array.ndim == 2 else int(array.shape[2])
        self.nodata = None

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)``."""
        return self._array.shape[:2]

    @property
    def dtype(self) -> np.dtype:
        """Data type of the array (windows are served in it)."""
        return self._array.dtype

    def read(self, window: Window) -> np.ndarray:
        """Return a view of ``window`` (no copy, native dtype)."""
        row, col, h, w = window
        return self._array[row : row + h, col : col + w]


class ArraySink:
    """Collects cores into one array, allocated on the first write (band count from the data)."""

    def __init__(self, height: int, width: int) -> None:
        self._shape = (height, width)
        self.result: np.ndarray | None = None

    def write(self, window: Window, data: np.ndarray) -> None:
        """Store ``data`` at ``window``, allocating the result on the first call.

        A single write covering the whole image (whole-image execution) is kept as is, without
        a copy: the operation's output becomes the result.
        """
        if self.result is None and window == (0, 0, *self._shape):
            self.result = np.asarray(data, dtype=np.float64)
            return
        if self.result is None:
            self.result = np.empty(self._shape + data.shape[2:], dtype=np.float64)
        row, col, h, w = window
        self.result[row : row + h, col : col + w] = data


class TeeSink:
    """Forward every written window to several sinks (for example a file and a preview)."""

    def __init__(self, *sinks: BlockSink) -> None:
        self.sinks = sinks

    def write(self, window: Window, data: np.ndarray) -> None:
        """Write ``data`` to every sink."""
        for sink in self.sinks:
            sink.write(window, data)
