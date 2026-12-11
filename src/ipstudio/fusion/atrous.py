r"""The a trous ("with holes") undecimated wavelet transform, ported from the C++ fusion code.

Each level smooths the previous approximation with the cubic B-spline kernel
``h = [1, 4, 6, 4, 1] / 16`` applied separably, with ``2^j - 1`` zeros inserted between the taps
at level ``j`` (the holes), so the kernel widens without subsampling:

.. math::

    c_0 = f, \qquad c_{j+1} = h_j * c_j, \qquad w_{j+1} = c_j - c_{j+1}, \qquad
    f = c_J + \sum_{j=1}^{J} w_j .

Every plane keeps the image's full resolution and the reconstruction is a plain sum, exact to
rounding. Plane ``w_1`` holds the finest detail, about the Nyquist band, where a blurred image
has little signal left: its robust spread measures the noise (:func:`noise_sigma`), the classic
estimate of Starck and Murtagh (biased by fine texture; see its notes).

The C++ code wraps around the borders (periodic); ``mode="symmetric"`` (mirror) is the default
here, as it adds no false edges on real scenes, and ``mode="wrap"`` reproduces the C++ exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.core.validation import as_float_image
from ipstudio.spatial.convolution import MODES, pad_image

__all__ = [
    "B3_SPLINE",
    "Decomposition",
    "decompose",
    "levels_for_ratio",
    "noise_sigma",
    "plane_noise_factor",
]

#: The cubic B-spline smoothing kernel (symmetric, unit sum).
B3_SPLINE = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0

#: Converts a median absolute deviation into a Gaussian standard deviation.
MAD_TO_SIGMA = 1.0 / 0.6744897501960817


@dataclass(frozen=True)
class Decomposition:
    """Detail planes (finest first) and the final approximation, all at full resolution."""

    details: list[np.ndarray]
    approximation: np.ndarray

    @property
    def levels(self) -> int:
        """Number of detail planes."""
        return len(self.details)

    def reconstruct(self) -> np.ndarray:
        """Return the image: the approximation plus every detail plane."""
        return self.approximation + np.sum(self.details, axis=0)


def _smooth_band(band: np.ndarray, step: int, mode: str) -> np.ndarray:
    """B3-spline smoothing with holes of ``step``: five shifted slices per axis."""
    reach = 2 * step
    height, width = band.shape
    rows = pad_image(band, reach, 0, mode)
    horizontal = np.zeros((height + 2 * reach, width))
    padded = pad_image(rows[reach : reach + height], 0, reach, mode)
    for k, weight in enumerate(B3_SPLINE):
        horizontal[reach : reach + height] += weight * padded[:, k * step : k * step + width]
    horizontal = pad_image(horizontal[reach : reach + height], reach, 0, mode)
    result = np.zeros((height, width))
    for k, weight in enumerate(B3_SPLINE):
        result += weight * horizontal[k * step : k * step + height]
    return result


def _smooth(image: np.ndarray, step: int, mode: str) -> np.ndarray:
    if image.ndim == 2:
        return _smooth_band(image, step, mode)
    return np.stack(
        [_smooth_band(image[:, :, b], step, mode) for b in range(image.shape[2])], axis=2
    )


def decompose(image: np.ndarray, levels: int, *, mode: str = "symmetric") -> Decomposition:
    """Split ``image`` into ``levels`` detail planes and an approximation (bands separately)."""
    if levels < 1:
        raise ValueError(f"levels must be at least 1; got {levels}.")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode!r}.")
    current = as_float_image(image)
    if min(current.shape[:2]) <= 4 * 2 ** (levels - 1):
        raise ValueError(f"The image is too small for {levels} levels.")
    details = []
    for level in range(levels):
        smoother = _smooth(current, 2**level, mode)
        details.append(current - smoother)
        current = smoother
    return Decomposition(details, current)


def levels_for_ratio(ratio: int) -> int:
    """Levels that separate detail finer than a resolution ``ratio`` (a power of two): log2."""
    if ratio < 2 or ratio & (ratio - 1):
        raise ValueError(f"ratio must be a power of two of at least 2; got {ratio}.")
    return int(ratio).bit_length() - 1


def plane_noise_factor(level: int = 1) -> float:
    """Return the standard deviation unit white noise has in plane ``level`` (1 = finest).

    Computed exactly from the transform of an impulse: a linear transform maps white noise of
    variance 1 to variance ``sum(response^2)`` (0.891 for the finest plane).
    """
    size = 8 * 2**level + 1
    impulse = np.zeros((size, size))
    impulse[size // 2, size // 2] = 1.0
    plane = decompose(impulse, level, mode="wrap").details[level - 1]
    return float(np.sqrt(np.sum(plane**2)))


def noise_sigma(image: np.ndarray, *, mode: str = "symmetric", iterations: int = 10) -> float:
    """Estimate the standard deviation of additive white noise from the finest a trous plane.

    Starck and Murtagh's procedure: start from ``MAD(w_1) / 0.6745``, then repeatedly take the
    standard deviation of the coefficients within three of it (edges leave a few large ones), and
    divide by the plane's response to unit noise. It assumes the image itself has little detail
    at the finest scale. Satellite scenes often do not (SPOT 6, Pleiades Neo, Landsat 8 and
    Sentinel-2 tiles read 2 to 90 times too high), so when the blur is known, prefer the
    spectral estimate in :mod:`ipstudio.restoration.noise`.
    """
    data = as_float_image(image)
    finest = decompose(data, 1, mode=mode).details[0].ravel()
    sigma = float(np.median(np.abs(finest - np.median(finest)))) * MAD_TO_SIGMA
    for _ in range(iterations):
        inside = finest[np.abs(finest) < 3.0 * sigma]
        if inside.size < 2:
            break
        sigma = float(inside.std())
    return sigma / plane_noise_factor(1)
