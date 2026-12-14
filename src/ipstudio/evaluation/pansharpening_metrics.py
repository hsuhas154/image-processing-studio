r"""Quality of multi-band images: spectral angle, ERGAS, the Q index, and no-reference QNR.

With a reference (bands last, both images in reflectance):

* :func:`sam`: spectral angle mapper, the angle between the two spectra of a pixel, averaged, in
  degrees. It sees colour errors and ignores brightness errors.
* :func:`ergas`: ``100 / ratio * sqrt(mean_k (RMSE_k / mean_k)^2)``, the relative error of all
  bands in one number (Wald, 2000). Lower is better; below 3 is usually called good.
* :func:`q_index`: the universal image quality index (Wang and Bovik, 2002), in windows that
  overlap by half:

  .. math:: Q = \frac{4 \sigma_{xy} \mu_x \mu_y}{(\sigma_x^2 + \sigma_y^2)(\mu_x^2 + \mu_y^2)},

  which combines correlation, brightness and contrast (SSIM without its constants). 1 is perfect.
* :func:`spatial_correlation`: correlation of the images' Laplacians: is the detail right?

Without a reference, at full resolution (Alparone et al., 2008):

* :func:`d_lambda`: how much the Q index *between bands* changed from the MS to the fused image.
* :func:`d_s`: how much the Q index between each band and the PAN changed.
* :func:`qnr`: ``(1 - D_lambda)(1 - D_s)``, 1 at best.

QNR only asks that relations between images stay the same across scales. The interpolated MS
image keeps them well although it has no new detail at all, so QNR is read together with
:func:`spatial_correlation` against the PAN, never alone.

All of them depend on where zero is. Satellite digital numbers often have an offset (1000 in
recent Sentinel-2 products, about 5000 in Landsat), which hides errors: use reflectance.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ipstudio.core.validation import as_float_image, ensure_same_shape
from ipstudio.spatial.filters import laplacian

__all__ = [
    "d_lambda",
    "d_s",
    "ergas",
    "q_index",
    "qnr",
    "sam",
    "spatial_correlation",
]

#: Window of the Q index at PAN resolution, in pixels.
WINDOW = 32


def _pair(reference: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ensure_same_shape(reference, test, ("reference", "test"))
    ref, tst = as_float_image(reference), as_float_image(test)
    return (ref[:, :, None], tst[:, :, None]) if ref.ndim == 2 else (ref, tst)


def sam(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean angle between the spectra, in degrees (pixels with an all-zero spectrum left out)."""
    ref, tst = _pair(reference, test)
    if ref.shape[2] < 2:
        raise ValueError("The spectral angle needs at least two bands.")
    lengths = np.linalg.norm(ref, axis=2) * np.linalg.norm(tst, axis=2)
    valid = lengths > 0
    # atan2 stays accurate for tiny angles, where arccos loses half its digits.
    u = ref[valid] / np.linalg.norm(ref[valid], axis=1, keepdims=True)
    v = tst[valid] / np.linalg.norm(tst[valid], axis=1, keepdims=True)
    angle = 2.0 * np.arctan2(np.linalg.norm(u - v, axis=1), np.linalg.norm(u + v, axis=1))
    return float(np.degrees(angle.mean()))


def ergas(reference: np.ndarray, test: np.ndarray, ratio: float) -> float:
    """Relative global error in percent, scaled by the resolution ratio (0 is perfect)."""
    ref, tst = _pair(reference, test)
    means = ref.mean(axis=(0, 1))
    if np.any(means == 0):
        raise ValueError("A reference band has a mean of zero.")
    errors = ((ref - tst) ** 2).mean(axis=(0, 1)) / means**2
    return float(100.0 / ratio * np.sqrt(errors.mean()))


def _window_means(image: np.ndarray, window: int) -> np.ndarray:
    """Mean of ``window x window`` squares placed every half window (even ``window``)."""
    half = window // 2
    rows, cols = (s // half for s in image.shape)
    if min(rows, cols) < 2:
        raise ValueError(f"The image {image.shape} is smaller than the window of {window} px.")
    cells = image[: rows * half, : cols * half].reshape(rows, half, cols, half).mean(axis=(1, 3))
    return (cells[:-1, :-1] + cells[1:, :-1] + cells[:-1, 1:] + cells[1:, 1:]) / 4.0


class _Local:
    """A band's local statistics, computed once and shared by every comparison it is in."""

    def __init__(self, band: np.ndarray, window: int) -> None:
        if window < 2 or window % 2:
            raise ValueError(f"window must be a positive even number; got {window}.")
        self.window = window
        self.shift = float(band.mean())  # centring keeps variances accurate on a large mean
        self.centred = band - self.shift
        local = _window_means(self.centred, window)
        self.variance = np.maximum(_window_means(self.centred**2, window) - local**2, 0.0)
        self.local, self.mean = local, local + self.shift


def _q(x: _Local, y: _Local) -> float:
    """Mean Q index of two bands."""
    covariance = _window_means(x.centred * y.centred, x.window) - x.local * y.local
    spread, level = x.variance + y.variance, x.mean**2 + y.mean**2
    product = x.mean * y.mean
    tiny = 1e-12 * max(float(np.mean(level)), np.finfo(float).tiny)
    q = np.ones_like(spread)  # two flat windows of equal level are identical
    textured = (spread > tiny) & (level > 0)
    q[textured] = (4.0 * covariance * product)[textured] / (spread * level)[textured]
    flat = ~textured & (level > 0)
    q[flat] = 2.0 * product[flat] / level[flat]
    return float(q.mean())


def _locals(image: np.ndarray, window: int) -> list[_Local]:
    return [_Local(image[:, :, b], window) for b in range(image.shape[2])]


def q_index(reference: np.ndarray, test: np.ndarray, window: int = WINDOW) -> float:
    """Universal image quality index, mean of all windows and bands."""
    ref, tst = _pair(reference, test)
    pairs = zip(_locals(ref, window), _locals(tst, window), strict=True)
    return float(np.mean([_q(x, y) for x, y in pairs]))


def spatial_correlation(reference: np.ndarray, test: np.ndarray) -> float:
    """Correlation of the Laplacians, mean of the bands.

    A single-band ``reference`` (the PAN) is compared with every band of ``test``.
    """
    ref, tst = np.atleast_3d(as_float_image(reference)), np.atleast_3d(as_float_image(test))
    if ref.shape[2] == 1:
        ref = np.broadcast_to(ref, tst.shape)
    ensure_same_shape(ref, tst, ("reference", "test"))
    values = []
    for b in range(tst.shape[2]):
        x, y = (laplacian(image[:, :, b]).ravel() for image in (ref, tst))
        values.append(np.corrcoef(x, y)[0, 1])
    return float(np.mean(values))


def _ms_window(window: int, ratio: int) -> int:
    """Window covering the same ground in the MS image: even, and at least 4 pixels."""
    return max(2 * round(window / ratio / 2), 4)


def d_lambda(ms: np.ndarray, fused: np.ndarray, ratio: int, window: int = WINDOW) -> float:
    """Spectral distortion: mean change of the Q index between every two bands.

    The windows cover the same ground in both images (``window / ratio`` pixels in the MS).
    """
    low, high = as_float_image(ms), as_float_image(fused)
    if low.ndim != 3 or high.ndim != 3 or low.shape[2] != high.shape[2] or low.shape[2] < 2:
        raise ValueError("Both images need the same bands, at least two, last.")
    small, large = _locals(low, _ms_window(window, ratio)), _locals(high, window)
    changes = [
        _q(small[i], small[j]) - _q(large[i], large[j])
        for i, j in combinations(range(low.shape[2]), 2)
    ]
    return float(np.mean(np.abs(changes)))


def d_s(
    ms: np.ndarray,
    fused: np.ndarray,
    pan: np.ndarray,
    pan_low: np.ndarray,
    ratio: int,
    window: int = WINDOW,
) -> float:
    """Spatial distortion: mean change of the Q index between each band and the PAN.

    ``pan_low`` is the PAN degraded to the MS grid.
    """
    low, high = as_float_image(ms), as_float_image(fused)
    ensure_same_shape(pan, high[:, :, 0], ("pan", "fused"))
    ensure_same_shape(pan_low, low[:, :, 0], ("pan_low", "ms"))
    small = _ms_window(window, ratio)
    at_ms, at_pan = _Local(as_float_image(pan_low), small), _Local(as_float_image(pan), window)
    changes = [
        _q(x, at_ms) - _q(y, at_pan)
        for x, y in zip(_locals(low, small), _locals(high, window), strict=True)
    ]
    return float(np.mean(np.abs(changes)))


def qnr(spectral: float, spatial: float) -> float:
    """Quality with no reference, from ``D_lambda`` and ``D_s``."""
    return (1.0 - spectral) * (1.0 - spatial)
