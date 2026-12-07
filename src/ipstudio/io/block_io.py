"""Streaming raster files through the block engine.

:class:`RasterSource` serves windows from one file or from several single-grid files stacked as
bands (Landsat and Sentinel-2 deliver one file per band). :class:`GeoTiffSink` writes output
windows into a tiled, compressed GeoTIFF that inherits the input georeferencing. Together with
:func:`ipstudio.core.blocks.process_blocks` they process scenes of any size while holding only
a handful of blocks in memory.

GDAL dataset handles are not thread-safe, so every worker thread opens its own read handles;
writes happen only in the calling thread.
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window

from ipstudio.core.blocks import (
    DEFAULT_BLOCK_SIZE,
    BlockOperation,
    BlockReport,
    block_grid,
    run_blocks,
)
from ipstudio.core.execution import execute
from ipstudio.core.planning import ExecutionPlan, MemoryPolicy, load_memory_policy, plan_execution
from ipstudio.io.raster_io import describe_raster

__all__ = ["GeoTiffSink", "RasterSource", "process_raster", "reduce_raster"]


class RasterSource:
    """Read windows from one raster file or a stack of files on the same grid.

    Parameters
    ----------
    paths : path or sequence of paths
        Files to read. Several files must share size, transform and CRS.
    bands : sequence of sequence of int, optional
        1-based band indices to read from each file (all bands when omitted).
    band_names : sequence of str, optional
        Names of the stacked bands, in order.
    """

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        *,
        bands: Sequence[Sequence[int]] | None = None,
        band_names: Sequence[str] | None = None,
    ) -> None:
        self.paths = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
        infos = [describe_raster(p) for p in self.paths]
        first = infos[0]
        for info in infos[1:]:
            if (info.height, info.width, info.transform, info.crs) != (
                first.height,
                first.width,
                first.transform,
                first.crs,
            ):
                raise ValueError(f"{info.path.name} is not on the grid of {first.path.name}.")
        self.bands = (
            [list(b) for b in bands] if bands else [list(range(1, i.count + 1)) for i in infos]
        )
        self.n_bands = sum(len(b) for b in self.bands)
        self.band_names = (
            tuple(band_names)
            if band_names
            else tuple(f"band{i}" for i in range(1, self.n_bands + 1))
        )
        if len(self.band_names) != self.n_bands:
            raise ValueError(f"{self.n_bands} band(s) but {len(self.band_names)} name(s).")
        self.transform: Affine = first.transform
        self.crs = first.crs
        self.nodata = first.nodata
        self.dtype = first.dtype
        self._shape = (first.height, first.width)
        self._local = threading.local()
        self._opened: list[Any] = []
        self._lock = threading.Lock()

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)``."""
        return self._shape

    def read(self, window: tuple[int, int, int, int]) -> np.ndarray:
        """Read a window as ``float64``; one band gives ``(h, w)``, several ``(h, w, b)``."""
        row, col, h, w = window
        rio_window = Window(col_off=col, row_off=row, width=w, height=h)
        parts = [
            ds.read(indexes, window=rio_window)
            for ds, indexes in zip(self._datasets(), self.bands, strict=True)
        ]
        data = np.concatenate(parts, axis=0).astype(np.float64)
        return data[0] if data.shape[0] == 1 else np.moveaxis(data, 0, -1)

    def close(self) -> None:
        """Close every dataset handle opened by any thread."""
        with self._lock:
            for dataset in self._opened:
                dataset.close()
            self._opened.clear()
        self._local = threading.local()

    def __enter__(self) -> RasterSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _datasets(self) -> list[Any]:
        datasets = getattr(self._local, "datasets", None)
        if datasets is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", NotGeoreferencedWarning)
                datasets = [rasterio.open(p) for p in self.paths]
            self._local.datasets = datasets
            with self._lock:
                self._opened.extend(datasets)
        return datasets


class GeoTiffSink:
    """Write output windows into a new tiled, compressed GeoTIFF.

    Parameters
    ----------
    path : str or Path
        Output file (parent folders are created).
    height, width : int
        Output size.
    n_bands : int
        Output band count.
    dtype : str
        Storage type; integer types are rounded and clipped.
    transform, crs : optional
        Georeferencing (usually the source's).
    nodata : float, optional
        Nodata value recorded in the file.
    band_names : sequence of str, optional
        Band descriptions.
    """

    def __init__(
        self,
        path: str | Path,
        height: int,
        width: int,
        n_bands: int,
        dtype: str = "float32",
        *,
        transform: Affine | None = None,
        crs: str | None = None,
        nodata: float | None = None,
        band_names: Sequence[str] | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.dtype = np.dtype(dtype)
        self.n_bands = int(n_bands)
        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": self.n_bands,
            "dtype": dtype,
            "transform": transform or Affine.identity(),
            "crs": crs,
            "nodata": nodata,
            "compress": "deflate",
            "predictor": 3 if self.dtype.kind == "f" else 2,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "BIGTIFF": "IF_SAFER",
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            self._dataset = rasterio.open(self.path, "w", **profile)
        if band_names:
            for index, name in enumerate(band_names, start=1):
                self._dataset.set_band_description(index, name)

    def write(self, window: tuple[int, int, int, int], data: np.ndarray) -> None:
        """Write one window (``(h, w)`` or ``(h, w, b)``)."""
        row, col, h, w = window
        array = data[None] if data.ndim == 2 else np.moveaxis(data, -1, 0)
        if array.shape[0] != self.n_bands:
            raise ValueError(f"Sink expects {self.n_bands} band(s), got {array.shape[0]}.")
        if self.dtype.kind in "iu":
            info = np.iinfo(self.dtype)
            array = np.clip(np.rint(array), info.min, info.max)
        self._dataset.write(
            array.astype(self.dtype, copy=False),
            window=Window(col_off=col, row_off=row, width=w, height=h),
        )

    def close(self) -> None:
        """Flush and close the file."""
        self._dataset.close()

    def __enter__(self) -> GeoTiffSink:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def process_raster(
    source: RasterSource,
    operation: BlockOperation,
    out_path: str | Path,
    *,
    plan: ExecutionPlan | None = None,
    policy: MemoryPolicy | None = None,
    out_bands: int | None = None,
    out_band_names: Sequence[str] | None = None,
    dtype: str = "float32",
    progress: Callable[[int, int], None] | None = None,
) -> tuple[BlockReport, ExecutionPlan]:
    """Run an operation over a raster source and write a georeferenced GeoTIFF.

    The run follows ``plan``; without one, the shared planner chooses whole-image or blocked
    execution within ``policy`` (the project memory policy by default), exactly as the app
    does. Output pixels whose input bands are all nodata are written as nodata.

    Returns
    -------
    report, plan : BlockReport, ExecutionPlan
        Timing summary and the plan that was executed.
    """
    height, width = source.shape
    if plan is None:
        plan = plan_execution(
            (height, width),
            source.n_bands,
            operation,
            policy or load_memory_policy(),
            read_bytes_per_pixel=8.0 * source.n_bands,
        )
    n_out = out_bands or source.n_bands
    names = out_band_names or (source.band_names if n_out == source.n_bands else None)
    with GeoTiffSink(
        out_path,
        height,
        width,
        n_out,
        dtype,
        transform=source.transform,
        crs=source.crs,
        nodata=source.nodata,
        band_names=names,
    ) as sink:
        report = execute(source, operation, sink, plan, nodata=source.nodata, progress=progress)
    return report, plan


def reduce_raster(
    source: RasterSource,
    update: Callable[[np.ndarray], None],
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """First pass of a two-pass operation: feed every block (no halo) to ``update``.

    Blocks are read in parallel; ``update`` (for example an accumulator's ``update`` method)
    runs in the calling thread, in block order.

    Returns
    -------
    int
        Number of blocks read.
    """
    height, width = source.shape
    blocks = block_grid(height, width, block_size, halo=0)
    return run_blocks(
        blocks,
        lambda block: source.read(block.read_window),
        lambda _block, data: update(data),
        workers=workers,
        progress=progress,
    )
