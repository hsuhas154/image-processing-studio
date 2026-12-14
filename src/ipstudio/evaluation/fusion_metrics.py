r"""Fusion quality without a reference: how much of the source images reached the result.

When the true all-sharp image is unknown, a fused image ``F`` can only be compared with its
sources ``A`` and ``B``:

* :func:`edge_transfer` is ``Q^{AB/F}`` of Xydeas and Petrovic (2000). Sobel gradients give every
  pixel an edge strength ``g`` and an orientation ``a``. The strength and orientation kept from
  ``A`` are

  .. math::

      G^{AF} = \frac{\min(g_A, g_F)}{\max(g_A, g_F)}, \qquad
      O^{AF} = \frac{\bigl|\,|a_A - a_F| - \pi/2\,\bigr|}{\pi/2},

  each passed through a sigmoid ``\Gamma / (1 + e^{\kappa (x - \sigma)})`` that forgives small
  losses, then multiplied. The mean over the image is weighted by the source's edge strength, so
  flat areas do not count. The published constants give 0.975 for a perfect result, not 1.
* :func:`mutual_information` is the information two images share, in bits, from their joint
  histogram.
* :func:`information_transfer` scales it by the images' entropies (Hossny et al., 2008), since
  the raw sum ``MI(A, F) + MI(B, F)`` favours whichever source has the larger entropy. It is 2
  when both sources equal the result.

These measure *transfer*, not truth: noise is also edges and information. A plain copy of ``A``
shares everything with ``A``. Prefer PSNR or SSIM whenever a reference exists.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ipstudio.core.validation import as_float_image, ensure_same_shape
from ipstudio.spatial.convolution import correlate

__all__ = ["edge_transfer", "information_transfer", "mutual_information"]

SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
#: Xydeas and Petrovic's sigmoid constants: (Gamma, kappa, sigma).
STRENGTH = (0.9994, -15.0, 0.5)
ORIENTATION = (0.9879, -22.0, 0.8)
#: Histogram bins per image. The joint histogram has their square, and too few pixels per cell
#: read as shared information: 64 keeps that error below 0.02 bits on a 512 x 512 image.
BINS = 64


def _bands(image: np.ndarray) -> list[np.ndarray]:
    data = as_float_image(image)
    return [data] if data.ndim == 2 else [data[:, :, b] for b in range(data.shape[2])]


def _sigmoid(x: np.ndarray, constants: tuple[float, float, float]) -> np.ndarray:
    gamma, kappa, centre = constants
    return gamma / (1.0 + np.exp(kappa * (x - centre)))


def _edges(band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = correlate(band, SOBEL_X, mode="symmetric")
    gy = correlate(band, SOBEL_X.T, mode="symmetric")
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def _kept(
    source: tuple[np.ndarray, np.ndarray], fused: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """Share of the source's edge kept at each pixel."""
    (g_s, a_s), (g_f, a_f) = source, fused
    larger = np.maximum(g_s, g_f)
    strength = np.divide(np.minimum(g_s, g_f), larger, out=np.zeros_like(larger), where=larger > 0)
    # Orientation has no sign: directions pi apart are the same edge.
    apart = np.abs(a_s - a_f) % np.pi
    orientation = np.abs(apart - np.pi / 2) / (np.pi / 2)
    return _sigmoid(strength, STRENGTH) * _sigmoid(orientation, ORIENTATION)


def edge_transfer(sources: Sequence[np.ndarray], fused: np.ndarray) -> float:
    """``Q^{AB/F}``: edge information carried from the sources into the result (0 to 0.975)."""
    for source in sources:
        ensure_same_shape(source, fused, ("source", "fused"))
    totals = []
    for b, result in enumerate(_bands(fused)):
        if all(np.ptp(_bands(source)[b]) == 0 for source in sources):
            raise ValueError("The sources have no edges (constant images).")
        edges = _edges(result)
        kept = weight = 0.0
        for source in sources:
            origin = _edges(_bands(source)[b])
            kept += float((_kept(origin, edges) * origin[0]).sum())
            weight += float(origin[0].sum())
        totals.append(kept / weight)
    return float(np.mean(totals))


def _levels(band: np.ndarray, bins: int) -> np.ndarray:
    """Band values as bin numbers; the extreme 0.1% at each end share the outer bins."""
    low, high = np.percentile(band, [0.1, 99.9])
    if high <= low:
        low, high = float(band.min()), float(band.max())
    if high <= low:
        return np.zeros(band.size, dtype=np.int64)
    scaled = (band.ravel() - low) / (high - low) * bins
    return np.clip(scaled, 0, bins - 1).astype(np.int64)


def _entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _shared(a: np.ndarray, b: np.ndarray, bins: int) -> tuple[float, float, float]:
    """Mutual information of two bands and the entropy of each."""
    x, y = _levels(a, bins), _levels(b, bins)
    joint = np.bincount(x * bins + y, minlength=bins * bins).reshape(bins, bins)
    h_a, h_b = _entropy(joint.sum(axis=1)), _entropy(joint.sum(axis=0))
    return h_a + h_b - _entropy(joint), h_a, h_b


def mutual_information(a: np.ndarray, b: np.ndarray, *, bins: int = BINS) -> float:
    """Information the images share, in bits per pixel (bands averaged)."""
    ensure_same_shape(a, b, ("a", "b"))
    pairs = zip(_bands(a), _bands(b), strict=True)
    return float(np.mean([_shared(x, y, bins)[0] for x, y in pairs]))


def information_transfer(
    sources: Sequence[np.ndarray], fused: np.ndarray, *, bins: int = BINS
) -> float:
    """Sum over the sources of ``2 MI(S, F) / (H(S) + H(F))``: 2 at most for two sources."""
    total = 0.0
    for source in sources:
        ensure_same_shape(source, fused, ("source", "fused"))
        shares = []
        for s, f in zip(_bands(source), _bands(fused), strict=True):
            mutual, h_s, h_f = _shared(s, f, bins)
            shares.append(2.0 * mutual / (h_s + h_f) if h_s + h_f > 0 else 0.0)
        total += float(np.mean(shares))
    return total
