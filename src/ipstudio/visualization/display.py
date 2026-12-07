"""Turning arrays in native units (8-bit, 12-bit, reflectance) into displayable images.

Satellite products use only a small part of their 16-bit range, so a linear min-max mapping
looks almost black. The standard remedy is a percentile stretch: map the ``low`` and ``high``
percentiles of each band to 0 and 1 and clip outside. Stretching is a *display* operation
only; it is never applied to data that feeds a quantitative algorithm.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ipstudio.core.types import Raster
from ipstudio.core.validation import as_float_image, ensure_in_range

__all__ = [
    "PreviewAccumulator",
    "composite",
    "finest_visible_period",
    "fit_for_display",
    "linear_stretch",
    "outline_box",
    "percentile_limits",
    "percentile_stretch",
    "preview_factor",
    "to_uint8",
]


def percentile_stretch(
    image: np.ndarray,
    low: float = 2.0,
    high: float = 98.0,
    *,
    per_band: bool = True,
    nodata: float | None = None,
) -> np.ndarray:
    """Linearly map the ``[low, high]`` percentiles to ``[0, 1]`` and clip.

    Parameters
    ----------
    image : np.ndarray
        ``(H, W)`` or ``(H, W, B)`` array in any units.
    low, high : float
        Percentiles in [0, 100] with ``low < high``.
    per_band : bool
        Stretch every band with its own percentiles (best contrast) or all bands with shared
        percentiles (preserves relative band brightness, i.e. colour balance).
    nodata : float, optional
        Value excluded from the percentile computation and shown as 0.

    Returns
    -------
    np.ndarray
        ``float64`` image in [0, 1] with the input shape.
    """
    image = as_float_image(image)
    ensure_in_range(low, "low", 0, 100)
    ensure_in_range(high, "high", 0, 100)
    if low >= high:
        raise ValueError(f"low must be < high; got {low} and {high}.")

    data = image if image.ndim == 3 else image[:, :, None]
    valid = np.ones(data.shape[:2], dtype=bool)
    if nodata is not None:
        valid = ~np.all(data == nodata, axis=2)
    if not valid.any():
        return np.zeros_like(image)

    samples = data[valid]  # (N, B)
    if per_band:
        lo, hi = np.percentile(samples, [low, high], axis=0)
    else:
        lo, hi = np.percentile(samples, [low, high])
        lo, hi = np.full(data.shape[2], lo), np.full(data.shape[2], hi)
    span = np.where(hi > lo, hi - lo, 1.0)
    out = np.clip((data - lo) / span, 0.0, 1.0)
    out[~valid] = 0.0
    return out if image.ndim == 3 else out[:, :, 0]


def composite(raster: Raster, bands: Sequence[str], **stretch_kwargs: float | bool) -> np.ndarray:
    """Build a stretched 3-band composite (true or false colour) from named bands."""
    if len(bands) != 3:
        raise ValueError(f"A composite needs exactly 3 bands; got {list(bands)}.")
    stacked = np.stack([raster.band(name) for name in bands], axis=2)  # repeats allowed
    stretch_kwargs.setdefault("nodata", raster.nodata)
    return percentile_stretch(stacked, **stretch_kwargs)


def to_uint8(image01: np.ndarray) -> np.ndarray:
    """Convert a [0, 1] float image to ``uint8`` with rounding."""
    return np.rint(np.clip(image01, 0.0, 1.0) * 255.0).astype(np.uint8)


def preview_factor(height: int, width: int, max_side: int) -> int:
    """Block size ``k`` of display previews: ``ceil(longer side / max_side)``, at least 1."""
    return max(1, int(np.ceil(max(height, width) / max_side)))


class PreviewAccumulator:
    """Build the display preview of an output while it is written window by window.

    Implements the block-sink interface (``write(window, data)``). Every window adds its pixel
    sums into ``k x k`` preview cells; once all windows have been written, :attr:`preview`
    equals :func:`fit_for_display` of the full output, without the full output ever being held
    in memory or read back from disk.
    """

    def __init__(self, height: int, width: int, max_side: int = 2048) -> None:
        self.factor = preview_factor(height, width, max_side)
        self.out_shape = (height // self.factor, width // self.factor)
        if self.factor == 1:
            self.out_shape = (height, width)
        self._sum: np.ndarray | None = None

    def write(self, window: tuple[int, int, int, int], data: np.ndarray) -> None:
        """Add one written window."""
        row, col, h, w = window
        k = self.factor
        out_h, out_w = self.out_shape
        values = data if data.ndim == 3 else data[:, :, None]
        if self._sum is None:
            self._sum = np.zeros((out_h, out_w, values.shape[2]))
        rows = np.arange(row, row + h) // k
        cols = np.arange(col, col + w) // k
        # Rows and columns beyond the last whole preview cell are dropped. They always form a
        # suffix, so slicing (a view) suffices; boolean masks would copy the whole window.
        n_rows = int(np.count_nonzero(rows < out_h))
        n_cols = int(np.count_nonzero(cols < out_w))
        if n_rows == 0 or n_cols == 0:
            return
        values = values[:n_rows, :n_cols]
        rows, cols = rows[:n_rows], cols[:n_cols]
        row_starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        col_starts = np.flatnonzero(np.r_[True, cols[1:] != cols[:-1]])
        # No float copy of the window: reduceat accumulates in float64 directly.
        sums = np.add.reduceat(
            np.add.reduceat(values, row_starts, axis=0, dtype=np.float64), col_starts, axis=1
        )
        self._sum[np.ix_(rows[row_starts], cols[col_starts])] += sums

    @property
    def preview(self) -> np.ndarray:
        """The finished preview (``float64``), 2-D for single-band outputs."""
        if self._sum is None:
            raise RuntimeError("Nothing has been written yet.")
        mean = self._sum / (self.factor * self.factor)
        return mean[:, :, 0] if mean.shape[2] == 1 else mean


def fit_for_display(image: np.ndarray, max_side: int = 2048) -> np.ndarray:
    """Shrink an image by block averaging so its longer side is at most ``max_side`` pixels.

    For *display only*: a browser cannot usefully show more pixels than the screen has, and
    sending a full-resolution 100-megapixel array would stall the app. Processing always runs
    on the full-resolution data. Each output pixel is the mean of a ``k x k`` block
    (``k = ceil(longer side / max_side)``), computed band by band in the input's dtype, so no
    full-size float copy is made and any image width is supported.

    Returns
    -------
    np.ndarray
        ``float64`` preview (the input itself, as float64, if it is already small enough).
    """
    height, width = image.shape[:2]
    factor = preview_factor(height, width, max_side)
    if factor <= 1:
        return np.asarray(image, dtype=np.float64)
    out_h, out_w = height // factor, width // factor
    if image.ndim == 2:
        return _block_mean(image, factor, out_h, out_w)
    return np.stack(
        [_block_mean(image[:, :, b], factor, out_h, out_w) for b in range(image.shape[2])],
        axis=2,
    )


def _block_mean(band: np.ndarray, factor: int, out_h: int, out_w: int) -> np.ndarray:
    """Mean of non-overlapping ``factor x factor`` blocks, accumulated one block row at a time."""
    out = np.empty((out_h, out_w))
    for row in range(out_h):
        strip = band[row * factor : (row + 1) * factor, : out_w * factor]
        out[row] = strip.reshape(factor, out_w, factor).mean(axis=(0, 2))
    return out


def percentile_limits(
    image: np.ndarray, low: float = 2.0, high: float = 98.0, *, per_band: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``low`` and ``high`` percentiles (per band, or shared across bands)."""
    image = as_float_image(image)
    data = image if image.ndim == 3 else image[:, :, None]
    samples = data.reshape(-1, data.shape[2])
    if per_band:
        lo, hi = np.percentile(samples, [low, high], axis=0)
    else:
        lo, hi = np.percentile(samples, [low, high])
        lo, hi = np.full(data.shape[2], lo), np.full(data.shape[2], hi)
    return lo, hi


def linear_stretch(image: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Map ``[lo, hi]`` to ``[0, 1]`` and clip; use limits from a reference image to compare."""
    image = as_float_image(image)
    data = image if image.ndim == 3 else image[:, :, None]
    span = np.where(hi > lo, hi - lo, 1.0)
    out = np.clip((data - lo) / span, 0.0, 1.0)
    return out if image.ndim == 3 else out[:, :, 0]


def finest_visible_period(width: int, shown_width: int) -> float:
    """Shortest spatial period (in image pixels) still visible when shown ``shown_width`` wide.

    Shrinking an image by a factor ``s = width / shown_width`` averages away every detail finer
    than two displayed pixels (the display's Nyquist limit), i.e. periods below ``2 s`` image
    pixels. At 1:1 or larger the limit is 2 pixels.
    """
    return 2.0 * max(1.0, width / max(1, shown_width))


def outline_box(
    image01: np.ndarray,
    top: int,
    left: int,
    bottom: int,
    right: int,
    *,
    colour: tuple[float, float, float] = (1.0, 0.9, 0.0),
) -> np.ndarray:
    """Return an RGB copy of a ``[0, 1]`` image with a rectangle outline (inclusive corners)."""
    out = image01.copy() if image01.ndim == 3 else np.repeat(image01[:, :, None], 3, axis=2)
    height, width = out.shape[:2]
    top, bottom = (int(np.clip(v, 0, height - 1)) for v in (min(top, bottom), max(top, bottom)))
    left, right = (int(np.clip(v, 0, width - 1)) for v in (min(left, right), max(left, right)))
    thickness = max(2, min(height, width) // 300)
    paint = np.asarray(colour)
    out[top : top + thickness, left : right + 1] = paint
    out[max(bottom - thickness + 1, 0) : bottom + 1, left : right + 1] = paint
    out[top : bottom + 1, left : left + thickness] = paint
    out[top : bottom + 1, max(right - thickness + 1, 0) : right + 1] = paint
    return out
