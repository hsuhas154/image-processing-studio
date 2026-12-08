r"""Contrast-limited adaptive histogram equalization (CLAHE), implemented from its definition.

Global equalization uses one mapping for the whole image, so a bright desert and a dark forest
in the same scene compete for the output range. Adaptive equalization gives every region its
own mapping: the image is divided into ``tile x tile`` pixel tiles, each tile's histogram is
equalized, and each pixel blends the mappings of the four nearest tile centres bilinearly, so
no seams appear between tiles.

Equalizing a nearly uniform tile would amplify its noise enormously (a few grey levels spread
over the whole range). CLAHE limits that: each tile histogram is clipped at

.. math::

    \beta = \max\!\left(1, \left\lfloor c \cdot \frac{N_{tile}}{L} \right\rfloor\right),

where ``c`` is the clip limit (a multiple of the average count per bin), ``N_tile`` the tile's
pixel count and ``L`` the number of bins; the clipped excess is redistributed evenly over all
bins. The slope of each tile's mapping, and so the contrast gain, is then at most about ``c``.
The clipping and redistribution follow the reference algorithm used by OpenCV, which the tests
compare against.

Tiles are defined in pixels and anchored at the image origin, so a block of a large raster and
the whole raster get the same tiles. The tile histograms are accumulated in one streaming
pass; the mapping is then applied block by block (it is a per-pixel lookup, no halo).

CLAHE is a visual-branch operation: the output is a ``[0, 1]`` display product.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.core.blocks import (
    ArraySource,
    BlockOperation,
    BlockSource,
    MemoryModel,
    Window,
    block_grid,
    run_blocks,
)

__all__ = ["ClaheMapping", "build_clahe", "clahe", "clahe_operation"]

#: Upper bound on ``tiles x bins`` counters (8 bytes each): larger tiles are needed beyond it.
MAX_COUNTERS = 64_000_000


@dataclass(frozen=True)
class ClaheMapping:
    """Per-tile equalization lookup tables of one band, ready to apply anywhere in the image.

    Attributes
    ----------
    tile : int
        Tile side in pixels (tiles are anchored at the image origin).
    shape : tuple of int
        ``(height, width)`` of the image the mapping was built for.
    low, high : float
        Value range quantized into the bins: bin ``k`` holds ``[low + k d, low + (k + 1) d)``.
    luts : np.ndarray
        ``(tiles_down, tiles_across, bins)`` mapping of each bin to ``[0, 1]`` per tile.
    """

    tile: int
    shape: tuple[int, int]
    low: float
    high: float
    luts: np.ndarray

    @property
    def bins(self) -> int:
        """Number of bins."""
        return int(self.luts.shape[2])

    def quantize(self, data: np.ndarray) -> np.ndarray:
        """Bin index of every value (values outside the range go to the end bins)."""
        scale = self.bins / (self.high - self.low)
        return np.clip(((data - self.low) * scale).astype(np.int64), 0, self.bins - 1)

    def apply(self, data: np.ndarray, window: Window | None = None) -> np.ndarray:
        """Map one band read from ``window`` of the image (the whole image by default).

        Each pixel blends the four nearest tiles' tables bilinearly. Tile centres lie at
        ``(i + 1/2) tile``; along each axis the fractional tile coordinate of pixel ``p`` is
        ``p / tile - 1/2`` (the convention of the reference implementation), clamped at the
        image borders.
        """
        row, col = (0, 0) if window is None else window[:2]
        height, width = data.shape
        bins = self.quantize(np.asarray(data, dtype=np.float64))
        rows_down, cols_across = self.luts.shape[:2]

        def axis(start: int, length: int, tiles: int):
            position = (np.arange(start, start + length) / self.tile) - 0.5
            first = np.floor(position).astype(np.int64)
            weight = position - first
            return np.clip(first, 0, tiles - 1), np.clip(first + 1, 0, tiles - 1), weight

        r0, r1, wr = axis(row, height, rows_down)
        c0, c1, wc = axis(col, width, cols_across)
        top = (1 - wc) * self.luts[r0[:, None], c0[None, :], bins] + wc * self.luts[
            r0[:, None], c1[None, :], bins
        ]
        bottom = (1 - wc) * self.luts[r1[:, None], c0[None, :], bins] + wc * self.luts[
            r1[:, None], c1[None, :], bins
        ]
        return (1 - wr)[:, None] * top + wr[:, None] * bottom


def _clip_and_redistribute(histogram: np.ndarray, limit: int) -> np.ndarray:
    """Clip one tile histogram at ``limit`` and spread the excess evenly (reference algorithm).

    The excess is split into an equal share for every bin plus a residual of single counts
    placed at regular intervals from the first bin.
    """
    bins = histogram.size
    clipped = np.minimum(histogram, limit)
    excess = int((histogram - clipped).sum())
    clipped += excess // bins
    residual = excess - (excess // bins) * bins
    if residual:
        step = max(bins // residual, 1)
        clipped[np.arange(0, bins, step)[:residual]] += 1
    return clipped


def build_clahe(
    image: np.ndarray | BlockSource,
    *,
    tile: int = 128,
    clip_limit: float = 2.0,
    bins: int | None = None,
    value_range: tuple[float, float] | None = None,
    band: int = 0,
    nodata: float | None = None,
    block: int = 1024,
) -> ClaheMapping:
    """Build the CLAHE mapping of one band in streaming passes over the image.

    Parameters
    ----------
    image : np.ndarray or BlockSource
        Single- or multi-band image (``band`` selects the band).
    tile : int
        Tile side in pixels.
    clip_limit : float
        Histogram clip limit as a multiple of the average count per bin (``<= 0``: no
        clipping, that is plain adaptive equalization).
    bins : int, optional
        Number of bins: 256 for 8-bit data, 1024 otherwise.
    value_range : tuple of float, optional
        ``(low, high)`` quantized into the bins; by default ``[0, 256)`` for 8-bit data and the
        image's minimum and maximum otherwise (one extra pass).
    nodata : float, optional
        Pixels equal to ``nodata`` are left out of the tile histograms.
    block : int
        Block side of the streaming passes.
    """
    source = ArraySource(np.asarray(image)) if isinstance(image, np.ndarray) else image
    height, width = source.shape
    dtype = np.dtype(getattr(source, "dtype", np.float64))
    eight_bit = dtype == np.uint8
    bins = bins or (256 if eight_bit else 1024)
    tiles_down, tiles_across = -(-height // tile), -(-width // tile)
    if tiles_down * tiles_across * bins > MAX_COUNTERS:
        raise ValueError(
            f"{tiles_down * tiles_across} tiles x {bins} bins is too many counters; use larger "
            "tiles or fewer bins."
        )
    blocks = block_grid(height, width, block, 0)

    def band_of(data: np.ndarray) -> np.ndarray:
        return data if data.ndim == 2 else data[:, :, band]

    if value_range is None and eight_bit:
        value_range = (0.0, 256.0)
    if value_range is None:
        bounds = [np.inf, -np.inf]

        def extend(_block, data: np.ndarray) -> None:
            values = band_of(data)
            values = values[values != nodata] if nodata is not None else values
            if values.size:
                bounds[0] = min(bounds[0], float(values.min()))
                bounds[1] = max(bounds[1], float(values.max()))

        run_blocks(blocks, lambda b: source.read(b.read_window), extend)
        if bounds[0] > bounds[1]:
            raise ValueError("The image has no valid pixels.")
        low, high = bounds
        value_range = (low, high + max(high - low, 1.0) * 1e-9)
    low, high = (float(v) for v in value_range)
    if not high > low:
        high = low + 1.0

    counts = np.zeros(tiles_down * tiles_across * bins, dtype=np.int64)
    mapping = ClaheMapping(tile, (height, width), low, high, np.zeros((1, 1, bins)))

    def accumulate(b, data: np.ndarray) -> None:
        row, col, h, w = b.read_window
        values = band_of(data)
        index = mapping.quantize(np.asarray(values, dtype=np.float64))
        tile_row = (np.arange(row, row + h) // tile)[:, None]
        tile_col = (np.arange(col, col + w) // tile)[None, :]
        flat = (tile_row * tiles_across + tile_col) * bins + index
        if nodata is not None:
            flat = flat[values != nodata]
        counts[:] += np.bincount(flat.ravel(), minlength=counts.size)

    run_blocks(blocks, lambda b: source.read(b.read_window), accumulate)

    histograms = counts.reshape(tiles_down, tiles_across, bins)
    luts = np.zeros(histograms.shape, dtype=np.float64)
    for i in range(tiles_down):
        for j in range(tiles_across):
            histogram = histograms[i, j].copy()
            pixels = int(histogram.sum())
            if pixels == 0:
                luts[i, j] = np.linspace(0.0, 1.0, bins)  # empty (all nodata): identity ramp
                continue
            if clip_limit > 0:
                limit = max(1, int(clip_limit * pixels / bins))
                histogram = _clip_and_redistribute(histogram, limit)
            luts[i, j] = np.cumsum(histogram) / pixels
    return ClaheMapping(tile, (height, width), low, high, np.clip(luts, 0.0, 1.0))


def clahe(
    image: np.ndarray,
    *,
    tile: int = 128,
    clip_limit: float = 2.0,
    bins: int | None = None,
    nodata: float | None = None,
) -> np.ndarray:
    """CLAHE of an in-memory image, band by band; returns ``[0, 1]`` floats."""
    data = np.asarray(image)
    planes = [data] if data.ndim == 2 else [data[:, :, b] for b in range(data.shape[2])]
    out = [
        build_clahe(p, tile=tile, clip_limit=clip_limit, bins=bins, nodata=nodata).apply(p)
        for p in planes
    ]
    return out[0] if data.ndim == 2 else np.stack(out, axis=2)


def clahe_operation(mappings: list[ClaheMapping]) -> BlockOperation:
    """Positional block operation applying one mapping per band (a per-pixel lookup)."""

    def func(data: np.ndarray, window: Window) -> np.ndarray:
        if data.ndim == 2:
            return mappings[0].apply(data, window)
        return np.stack([m.apply(data[:, :, b], window) for b, m in enumerate(mappings)], axis=2)

    return BlockOperation(
        func=func,
        halo=0,
        name="clahe",
        # Per band: float64 output (8). Single band: float copy, bin indices and the four
        # table lookups with their blends (about 9 x 8 bytes).
        memory=MemoryModel(per_band=8.0, work=72.0, extra=0.0, pad=0, margin=1.25),
        positional=True,
    )
