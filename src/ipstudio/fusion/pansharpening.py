r"""Pan-sharpening: the MS image's colours at the PAN image's resolution.

Every method here adds detail of the PAN to the interpolated MS image:

.. math:: \widehat{M}_k = \widetilde{M}_k + g_k\,(P - P_L)

with ``\widetilde{M}_k`` band ``k`` interpolated to the PAN grid, ``P_L`` a smooth version of the
PAN that should hold exactly what the MS image already shows, and ``g_k`` the injection gain.
The methods differ only in those two choices.

**Component substitution** takes ``P_L`` from the MS image itself: an intensity ``I``, a weighted
sum of its bands, is replaced by the PAN. Detail is sharp and forgiving of misregistration, but
where ``I`` and the PAN see different wavelengths the difference is not detail, and colours shift.

* ``PCA``: ``I`` is the first principal component. It follows the largest variance, whatever it
  is, which need not resemble the PAN (for SPOT 6 it is mostly near infrared).
* ``Gram-Schmidt, adaptive`` (GSA; Aiazzi et al., 2007): ``I`` is the weighted sum of bands that
  best explains the degraded PAN, and ``g_k = cov(M_k, I) / var(I)``.

**Multiresolution analysis** smooths the PAN. Colours are safer, since a smooth difference never
enters; the result depends on smoothing the PAN as much as the MS sensor does.

* ``A trous``: ``log2(ratio)`` levels of the wavelet transform, so its smoothing is fixed.
* ``MTF filter``: a Gaussian of the pair's measured blur, sampled on the MS grid and interpolated
  like the MS bands, so that ``P_L`` goes through all they went through.

**Gains.** *Additive* matches the PAN's contrast to the band's (``g_k = std(M_k) / std(P_L)``),
which injects visible detail into every band, related or not. *Regression* uses
``cov(M_k, P_L) / var(P_L)``: little detail where a band does not follow the PAN. *Proportional*
multiplies by ``P / P_L``, so a pixel's spectrum keeps its direction and only its length changes.

All inputs are reflectances: proportional gains need a true zero. Band statistics are gathered
first (:class:`Statistics`) and then held fixed, so a scene processed in blocks gets the same
result as one processed whole.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pywt

from ipstudio.core.statistics import MomentsAccumulator
from ipstudio.core.validation import as_float_image
from ipstudio.fusion.atrous import decompose, levels_for_ratio
from ipstudio.fusion.pca import pca_from_covariance
from ipstudio.fusion.resolution import Geometry, degrade_to_ms, upsample_to_pan

__all__ = [
    "METHODS",
    "Method",
    "Prepared",
    "Statistics",
    "apply_method",
    "pansharpen",
    "prepare",
]

#: Smallest smooth PAN reflectance a proportional gain divides by.
FLOOR = 1e-4
WAVELET = "db2"


@dataclass(frozen=True)
class Prepared:
    """Everything a method needs, on the PAN grid: PAN, its smooth version, interpolated MS."""

    pan: np.ndarray
    pan_low: np.ndarray
    ms: np.ndarray

    def stack(self) -> np.ndarray:
        """All channels in one array: PAN, smooth PAN, then the bands."""
        return np.dstack([self.pan, self.pan_low, self.ms])

    @classmethod
    def from_stack(cls, stack: np.ndarray) -> Prepared:
        """Undo :meth:`stack`."""
        return cls(stack[:, :, 0], stack[:, :, 1], stack[:, :, 2:])


def prepare(pan: np.ndarray, ms: np.ndarray, geometry: Geometry) -> Prepared:
    """Bring an MS image and the smoothed PAN onto the PAN grid."""
    pan, ms = as_float_image(pan), as_float_image(ms)
    if pan.ndim != 2 or ms.ndim != 3:
        raise ValueError(f"Expected a 2-D PAN and bands last; got {pan.shape} and {ms.shape}.")
    if pan.shape != tuple(geometry.ratio * s for s in ms.shape[:2]):
        raise ValueError(
            f"A PAN of {pan.shape} is not {geometry.ratio} times an MS image of {ms.shape[:2]}."
        )
    low = upsample_to_pan(degrade_to_ms(pan, geometry), geometry)
    return Prepared(pan, low, upsample_to_pan(ms, geometry))


@dataclass(frozen=True)
class Statistics:
    """Means and covariances of ``[PAN, smooth PAN, band 1, band 2, ...]`` over the scene."""

    mean: np.ndarray
    covariance: np.ndarray

    @classmethod
    def of(cls, prepared: Prepared) -> Statistics:
        """Measure them on a prepared image."""
        moments = MomentsAccumulator(prepared.ms.shape[2] + 2)
        moments.update(prepared.stack())
        return cls(moments.mean, moments.covariance)

    @property
    def low_std(self) -> float:
        """Spread of the smooth PAN."""
        return float(np.sqrt(self.covariance[1, 1])) or 1.0

    @property
    def band_means(self) -> np.ndarray:
        """Mean of every band."""
        return self.mean[2:]

    @property
    def bands(self) -> np.ndarray:
        """Covariance matrix of the bands."""
        return self.covariance[2:, 2:]

    @property
    def additive(self) -> np.ndarray:
        """Gains that match the PAN's contrast to each band's."""
        return np.sqrt(np.diag(self.bands)) / self.low_std

    @property
    def regression(self) -> np.ndarray:
        """Gains from regressing each band on the smooth PAN."""
        return self.covariance[2:, 1] / self.low_std**2

    def intensity(self) -> np.ndarray:
        """Band weights whose sum best explains the smooth PAN (least squares)."""
        return np.linalg.lstsq(self.bands, self.covariance[2:, 1], rcond=1e-10)[0]


def _interpolated(x: Prepared, _s: Statistics, _r: int, _a: float) -> np.ndarray:
    return x.ms.copy()


def _pca(x: Prepared, s: Statistics, _r: int, a: float) -> np.ndarray:
    pca = pca_from_covariance(s.band_means, s.bands)
    first = pca.components[0]
    matched = (x.pan - s.mean[1]) * np.sqrt(pca.variances[0]) / s.low_std
    difference = matched - (x.ms - pca.mean) @ first
    return x.ms + a * difference[:, :, None] * first


def _gsa(x: Prepared, s: Statistics, _r: int, a: float) -> np.ndarray:
    weights = s.intensity()
    intensity = (x.ms - s.band_means) @ weights
    gains = s.bands @ weights / max(float(weights @ s.bands @ weights), np.finfo(float).tiny)
    return x.ms + a * (x.pan - s.mean[1] - intensity)[:, :, None] * gains


def _atrous_detail(x: Prepared, ratio: int) -> np.ndarray:
    return x.pan - decompose(x.pan, levels_for_ratio(ratio)).approximation


def _atrous(x: Prepared, s: Statistics, ratio: int, a: float) -> np.ndarray:
    return x.ms + a * _atrous_detail(x, ratio)[:, :, None] * s.additive


def _pca_atrous(x: Prepared, s: Statistics, ratio: int, a: float) -> np.ndarray:
    pca = pca_from_covariance(s.band_means, s.bands)
    gain = np.sqrt(pca.variances[0]) / s.low_std
    return x.ms + a * gain * _atrous_detail(x, ratio)[:, :, None] * pca.components[0]


def _atrous_proportional(x: Prepared, s: Statistics, ratio: int, a: float) -> np.ndarray:
    count = x.ms.shape[2]
    gain = np.sqrt(s.bands.sum()) / count / s.low_std  # PAN contrast matched to the band mean
    share = x.ms / np.maximum(x.ms.mean(axis=2), FLOOR)[:, :, None]
    return x.ms + a * gain * _atrous_detail(x, ratio)[:, :, None] * share


def _dwt(x: Prepared, s: Statistics, ratio: int, a: float) -> np.ndarray:
    parts = pywt.wavedec2(x.pan, WAVELET, level=levels_for_ratio(ratio))
    parts[0] = np.zeros_like(parts[0])
    height, width = x.pan.shape
    detail = pywt.waverec2(parts, WAVELET)[:height, :width]
    return x.ms + a * detail[:, :, None] * s.additive


def _mtf_detail(x: Prepared) -> np.ndarray:
    return (x.pan - x.pan_low)[:, :, None]


def _mtf_additive(x: Prepared, s: Statistics, _r: int, a: float) -> np.ndarray:
    return x.ms + a * _mtf_detail(x) * s.additive


def _mtf_regression(x: Prepared, s: Statistics, _r: int, a: float) -> np.ndarray:
    return x.ms + a * _mtf_detail(x) * s.regression


def _mtf_proportional(x: Prepared, _s: Statistics, _r: int, a: float) -> np.ndarray:
    return x.ms + a * x.ms * _mtf_detail(x) / np.maximum(x.pan_low, FLOOR)[:, :, None]


Apply = Callable[[Prepared, Statistics, int, float], np.ndarray]


@dataclass(frozen=True)
class Method:
    """A pan-sharpening method: its function and what it needs."""

    apply: Apply
    family: str
    dyadic: bool = False  # needs a ratio that is a power of two


METHODS: dict[str, Method] = {
    "Interpolated MS": Method(_interpolated, "none"),
    "PCA": Method(_pca, "substitution"),
    "Gram-Schmidt, adaptive": Method(_gsa, "substitution"),
    "PCA + a trous": Method(_pca_atrous, "hybrid", dyadic=True),
    "A trous, additive": Method(_atrous, "multiresolution", dyadic=True),
    "A trous, proportional": Method(_atrous_proportional, "multiresolution", dyadic=True),
    "DWT, additive": Method(_dwt, "multiresolution", dyadic=True),
    "MTF filter, additive": Method(_mtf_additive, "multiresolution"),
    "MTF filter, regression": Method(_mtf_regression, "multiresolution"),
    "MTF filter, proportional": Method(_mtf_proportional, "multiresolution"),
}


def apply_method(
    name: str, prepared: Prepared, statistics: Statistics, ratio: int, strength: float = 1.0
) -> np.ndarray:
    """Run a method on prepared data with given statistics.

    ``strength`` scales the injected detail: 0 gives the
    interpolated MS image, 1 the method as published.
    """
    if name not in METHODS:
        raise ValueError(f"method must be one of {list(METHODS)}; got {name!r}.")
    return METHODS[name].apply(prepared, statistics, ratio, strength)


def pansharpen(
    pan: np.ndarray,
    ms: np.ndarray,
    geometry: Geometry,
    method: str = "MTF filter, regression",
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """Sharpen an MS image (bands last) with a PAN image, both in reflectance."""
    prepared = prepare(pan, ms, geometry)
    return apply_method(method, prepared, Statistics.of(prepared), geometry.ratio, strength)
