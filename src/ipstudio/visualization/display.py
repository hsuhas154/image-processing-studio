"""Turning arrays in native units (8-bit, 12-bit, reflectance) into displayable images.

Satellite products use only a small part of their 16-bit range, so a linear min-max mapping
looks almost black. The standard remedy is a percentile stretch: map the ``low`` and ``high``
percentiles of each band to 0 and 1 and clip outside. Stretching is a *display* operation
only; it is never applied to data that feeds a quantitative algorithm.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ipstudio.core.types import Raster
from ipstudio.core.validation import as_float_image, ensure_in_range

__all__ = [
    "composite",
    "fit_for_display",
    "linear_stretch",
    "percentile_limits",
    "percentile_stretch",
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


def fit_for_display(image: np.ndarray, max_side: int = 2048) -> np.ndarray:
    """Shrink an image by area averaging so its longer side is at most ``max_side`` pixels.

    For *display only*: a browser cannot usefully show more pixels than the screen has, and
    sending a full-resolution 100-megapixel array would stall the app. Processing always runs
    on the full-resolution data.
    """
    height, width = image.shape[:2]
    factor = max(height, width) / max_side
    if factor <= 1:
        return image
    size = (max(1, round(width / factor)), max(1, round(height / factor)))
    return cv2.resize(
        np.ascontiguousarray(image, dtype=np.float32), size, interpolation=cv2.INTER_AREA
    ).astype(np.float64)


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
