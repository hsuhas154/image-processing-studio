r"""Scoring pan-sharpening: Wald's protocol, and the checks possible at full resolution.

The sharp multispectral image that pan-sharpening aims at does not exist, so there are two ways
to judge a result:

* **Reduced resolution** (Wald et al., 1997). Degrade both images by the resolution ratio and
  sharpen the degraded pair. The result has the original MS image's resolution, which is then
  the reference. The assumption is that a method ranks the same at both scales.

  The degradation has to repeat the relation between the delivered images. Blurring both by the
  pair's own measured blur does that: the degraded PAN becomes exactly as sharp as the original
  MS image, so a perfect method returns the reference, and the degraded MS image is as much
  blurrier than the degraded PAN as the original MS image is than the original PAN.
* **Full resolution.** Sharpen the real pair and check what can be checked: the relations between
  bands and with the PAN (QNR), whether the PAN's detail arrived, and *consistency*: degrading
  the result must give back the MS image it came from (Wald's first property).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ipstudio.evaluation.image_quality import psnr, ssim
from ipstudio.evaluation.pansharpening_metrics import (
    d_lambda,
    d_s,
    ergas,
    q_index,
    qnr,
    sam,
    spatial_correlation,
)
from ipstudio.fusion.resolution import Geometry, degrade_to_ms

__all__ = ["ReducedPair", "evaluate_full", "evaluate_reduced", "ndvi", "ndvi_error", "reduce_pair"]

Sharpen = Callable[[np.ndarray, np.ndarray, Geometry], np.ndarray]


@dataclass(frozen=True)
class ReducedPair:
    """A degraded pair and the image its sharpened version should equal."""

    pan: np.ndarray
    ms: np.ndarray
    reference: np.ndarray
    geometry: Geometry


def reduce_pair(pan: np.ndarray, ms: np.ndarray, geometry: Geometry) -> ReducedPair:
    """Degrade a pair by its resolution ratio.

    The MS image is cropped to a multiple of the ratio. The reduced PAN is sampled at the MS pixel
    centres, so it lies exactly on the reference's grid, and the reduced MS grid is edge-aligned.
    """
    ratio = geometry.ratio
    height, width = (s - s % ratio for s in ms.shape[:2])
    reference = np.asarray(ms, dtype=np.float64)[:height, :width]
    small = degrade_to_ms(pan, geometry, (height, width))
    aligned = replace(geometry, offset=(0.0, 0.0))
    return ReducedPair(small, degrade_to_ms(reference, aligned), reference, aligned)


def ndvi(image: np.ndarray, bands: Sequence[str]) -> np.ndarray:
    """Vegetation index ``(NIR - red) / (NIR + red)`` of a reflectance image."""
    names = list(bands)
    red, nir = image[:, :, names.index("red")], image[:, :, names.index("nir")]
    total = nir + red
    return np.divide(nir - red, total, out=np.zeros_like(total), where=total > 1e-6)


def ndvi_error(
    reference: np.ndarray, fused: np.ndarray, bands: Sequence[str] | None
) -> float | None:
    """Mean absolute NDVI error (``None`` without red and near-infrared bands)."""
    if bands is None or not {"red", "nir"} <= set(bands):
        return None
    return float(np.abs(ndvi(reference, bands) - ndvi(fused, bands)).mean())


def evaluate_reduced(
    reduced: ReducedPair, fused: np.ndarray, bands: Sequence[str] | None = None
) -> dict[str, float | None]:
    """Score a sharpened reduced pair against the original MS image.

    A border of two reduced MS pixels, where interpolation leans on mirrored values, is left out.
    """
    edge = 2 * reduced.geometry.ratio
    inner = (slice(edge, -edge), slice(edge, -edge))
    reference, test = reduced.reference[inner], fused[inner]
    span = float(np.ptp(reference))
    return {
        "ERGAS": ergas(reference, test, reduced.geometry.ratio),
        "SAM": sam(reference, test),
        "Q": q_index(reference, test),
        "sCC": spatial_correlation(reference, test),
        "PSNR": psnr(reference, test, span),
        "SSIM": ssim(reference, test, span),
        "NDVI error": ndvi_error(reference, test, bands),
    }


def evaluate_full(
    pan: np.ndarray, ms: np.ndarray, fused: np.ndarray, geometry: Geometry
) -> dict[str, float]:
    """Check a sharpened full-resolution pair without a reference."""
    ratio = geometry.ratio
    pan_low = degrade_to_ms(pan, geometry, ms.shape[:2])
    spectral = d_lambda(ms, fused, ratio)
    spatial = d_s(ms, fused, pan, pan_low, ratio)
    inner = (slice(2, -2), slice(2, -2))
    back = degrade_to_ms(fused, geometry, ms.shape[:2])
    return {
        "D_lambda": spectral,
        "D_s": spatial,
        "QNR": qnr(spectral, spatial),
        "detail": spatial_correlation(pan, fused),
        "consistency": ergas(ms[inner], back[inner], ratio),
    }
