r"""Intensity transformations (point operations).

Each output pixel depends only on the input pixel at the same place, ``s = T(r)``.

* **Linear**, ``s = a r + b``: gain ``a`` changes contrast, offset ``b`` brightness.
* **Contrast stretch**, ``s = (r - r_lo) / (r_hi - r_lo)`` clipped to ``[0, 1]``. With ``r_lo``
  and ``r_hi`` at the 2nd and 98th percentiles this is the standard display stretch of remote
  sensing: satellite data use a small part of their 12 or 16-bit range, and a few saturated or
  dark pixels would waste the display range if the minimum and maximum were used.
  :func:`~ipstudio.visualization.display.percentile_stretch` applies it to an image in memory;
  :func:`percentile_range` gives exact percentiles of a raster of any size from a streamed
  histogram.
* **Power law (gamma)**, ``s = r^gamma`` on ``r`` in ``[0, 1]``: ``gamma < 1`` brightens the dark
  range (expands it, compresses the bright range), ``gamma > 1`` the opposite. Both ends stay
  fixed.
* **Logarithm**, ``s = log(1 + r) / log(1 + r_max)``: compresses a large dynamic range; the
  classic use is displaying a Fourier magnitude spectrum, whose values span many decades.

All of these are monotonic, so they reorder nothing; they are visual-branch operations (display
products) unless an explicit radiometric model calls for them. :func:`point_operation` wraps any
of them for block-by-block processing of full scenes (a point operation needs no halo).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ipstudio.core.blocks import BlockOperation, MemoryModel
from ipstudio.core.statistics import HistogramAccumulator
from ipstudio.core.validation import as_float_image
from ipstudio.spatial.histogram import Feed, build_histogram

__all__ = [
    "gamma_correct",
    "linear",
    "log_transform",
    "percentile_range",
    "point_operation",
    "stretch",
]


def linear(image: np.ndarray, gain: float = 1.0, offset: float = 0.0) -> np.ndarray:
    """Brightness and contrast: ``s = gain r + offset`` (float output, no clipping)."""
    return as_float_image(image) * float(gain) + float(offset)


def stretch(image: np.ndarray, low: np.ndarray | float, high: np.ndarray | float) -> np.ndarray:
    """Map ``[low, high]`` to ``[0, 1]`` and clip.

    ``low`` and ``high`` are scalars or one value per band. A band with ``high <= low`` is
    divided by 1 instead (its output is then 0 or 1 everywhere it is clipped).
    """
    data = as_float_image(image)
    three = data if data.ndim == 3 else data[:, :, None]
    low = np.broadcast_to(np.asarray(low, dtype=np.float64), (three.shape[2],))
    high = np.broadcast_to(np.asarray(high, dtype=np.float64), (three.shape[2],))
    span = np.where(high > low, high - low, 1.0)
    out = np.clip((three - low) / span, 0.0, 1.0)
    return out if data.ndim == 3 else out[:, :, 0]


def gamma_correct(image01: np.ndarray, gamma: float) -> np.ndarray:
    """Power law ``s = r^gamma`` on values in ``[0, 1]`` (inputs are clipped to that range)."""
    if gamma <= 0:
        raise ValueError(f"gamma must be positive; got {gamma}.")
    return np.clip(as_float_image(image01), 0.0, 1.0) ** float(gamma)


def log_transform(image: np.ndarray, maximum: float | None = None) -> np.ndarray:
    """Dynamic-range compression ``s = log(1 + r) / log(1 + r_max)`` for ``r >= 0``.

    ``maximum`` (``r_max``) defaults to the image maximum, so the output spans ``[0, 1]``;
    negative inputs are treated as 0.
    """
    data = np.maximum(as_float_image(image), 0.0)
    top = float(data.max()) if maximum is None else float(maximum)
    if top <= 0:
        return np.zeros_like(data)
    return np.log1p(np.minimum(data, top)) / np.log1p(top)


def percentile_range(
    feed: Feed,
    n_bands: int,
    dtype: np.dtype,
    *,
    low: float = 2.0,
    high: float = 98.0,
    per_band: bool = True,
    nodata: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Percentiles of a whole raster from a streamed histogram (two passes, bounded memory).

    Exact for integer data (one bin per value, numpy's ``"lower"`` method); to within one bin
    of 4096 for floating-point data. ``per_band=False`` pools all bands (one shared range,
    which keeps the colour balance of a composite).

    Returns
    -------
    low, high : np.ndarray
        One value per band (repeated when pooled).
    """
    if not 0.0 <= low < high <= 100.0:
        raise ValueError(f"Percentiles must satisfy 0 <= low < high <= 100; got {low}, {high}.")
    histogram = build_histogram(feed, n_bands, dtype, nodata=nodata)
    if not per_band:
        pooled = HistogramAccumulator(1, (histogram.low, histogram.high), histogram.bins)
        pooled.counts = histogram.counts.sum(axis=0, keepdims=True)
        histogram = pooled
    values = histogram.percentiles([low, high])  # (bands, 2)
    lows, highs = values[:, 0], values[:, 1]
    if not per_band:
        lows, highs = np.repeat(lows, n_bands), np.repeat(highs, n_bands)
    return lows, highs


def point_operation(func: Callable[[np.ndarray], np.ndarray], name: str) -> BlockOperation:
    """Wrap a point operation for block-by-block execution (no halo: nothing is local)."""
    return BlockOperation(
        func=lambda block: func(block),
        halo=0,
        name=name,
        # Per band: float copy and float output (8 + 8 bytes per pixel).
        memory=MemoryModel(per_band=16.0, work=0.0, extra=0.0, pad=0, margin=1.25),
    )
