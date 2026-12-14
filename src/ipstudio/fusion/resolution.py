r"""Moving between the PAN and the MS grid: upsampling, degrading, and the blur between them.

**Geometry.** A pair has a resolution ``ratio`` (PAN pixels per MS pixel along an axis) and an
``offset``: how far each MS pixel's centre lies from the centre of its ``ratio x ratio`` block of
PAN pixels, in PAN pixels (``TilePair.ms_center_offset_pan_px``, as ``(dx, dy)``). Counting pixel
centres from zero, MS pixel ``i`` sits at PAN position ``ratio i + (ratio - 1)/2 + offset``.
Leaving the offset out shifts the colours against the detail, by half a PAN pixel for Landsat and
Pleiades Neo.

**Blur.** An MS pixel does not only cover more ground: its optics and detector blur more. The MS
image is modelled as the PAN-resolution scene seen through a Gaussian of width ``sigma`` (PAN
pixels) and sampled on the MS grid. :func:`estimate_blur` finds ``sigma`` from the pair itself:
for the right width, the blurred and sampled PAN is best explained as a weighted sum of the MS
bands. That is the blur between the *delivered* images, after any restoration on the ground,
which published sensor MTFs do not give.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.core.validation import as_float_image

__all__ = [
    "BlurEstimate",
    "Geometry",
    "degrade_to_ms",
    "estimate_blur",
    "nyquist_gain",
    "upsample_to_pan",
]

#: Gaussian weights are cut at this many sigmas.
TRUNCATE = 4.0
#: Search limits for the blur, in MS pixels.
BLUR_RANGE = (0.15, 1.2)


@dataclass(frozen=True)
class Geometry:
    """How the MS grid relates to the PAN grid, and the MS blur in PAN pixels."""

    ratio: int
    offset: tuple[float, float] = (0.0, 0.0)
    sigma: float = 1.0

    def __post_init__(self) -> None:
        if int(self.ratio) != self.ratio or self.ratio < 2:
            raise ValueError(f"ratio must be an integer of at least 2; got {self.ratio}.")
        if not self.sigma > 0:
            raise ValueError(f"sigma must be positive; got {self.sigma}.")

    def centres(self, count: int, axis: int, first: int = 0) -> np.ndarray:
        """PAN positions of ``count`` MS pixel centres along an axis (0 rows, 1 columns)."""
        shift = self.offset[1] if axis == 0 else self.offset[0]
        return self.ratio * (np.arange(count) + first) + (self.ratio - 1) / 2.0 + shift


def nyquist_gain(sigma: float, ratio: int) -> float:
    """MTF of a Gaussian of ``sigma`` PAN pixels at the MS grid's Nyquist frequency."""
    return float(np.exp(-2.0 * (np.pi * sigma / (2.0 * ratio)) ** 2))


def _keys(x: np.ndarray) -> np.ndarray:
    """Keys' cubic convolution kernel (a = -1/2): exact for quadratics."""
    x = np.abs(x)
    near = (1.5 * x - 2.5) * x**2 + 1.0
    far = ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    return np.where(x <= 1.0, near, np.where(x < 2.0, far, 0.0))


def _weighted_rows(image: np.ndarray, index: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted sums of rows: output row ``i`` is ``sum_k weights[i, k] image[index[i, k]]``.

    Indices beyond the border are mirrored about it (the edge pixel repeats).
    """
    size = image.shape[0]
    folded = np.mod(index, 2 * size)
    folded = np.where(folded >= size, 2 * size - 1 - folded, folded)
    shape = (-1,) + (1,) * (image.ndim - 1)
    result = np.zeros((index.shape[0], *image.shape[1:]))
    for k in range(index.shape[1]):
        result += weights[:, k].reshape(shape) * image[folded[:, k]]
    return result


def _both_axes(image: np.ndarray, rows: tuple, cols: tuple) -> np.ndarray:
    """Apply :func:`_weighted_rows` along rows, then along columns."""
    partial = _weighted_rows(image, *rows)
    return np.swapaxes(_weighted_rows(np.swapaxes(partial, 0, 1), *cols), 0, 1)


def upsample_to_pan(
    ms: np.ndarray,
    geometry: Geometry,
    shape: tuple[int, int] | None = None,
    *,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Interpolate MS bands at the PAN pixel centres by cubic convolution.

    ``shape`` is the PAN size (``ratio`` times the MS size by default). For a window of a larger
    scene, ``origin`` is the PAN pixel of the output's corner, counted from the PAN pixel at the
    corner of the MS array.
    """
    data = as_float_image(ms)
    shape = shape or tuple(geometry.ratio * s for s in data.shape[:2])

    def taps(count: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
        first = geometry.centres(1, axis)[0]
        position = (np.arange(count) + origin[axis] - first) / geometry.ratio
        index = np.floor(position).astype(int)[:, None] + np.arange(-1, 3)
        return index, _keys(position[:, None] - index)

    return _both_axes(data, taps(shape[0], 0), taps(shape[1], 1))


def degrade_to_ms(
    image: np.ndarray,
    geometry: Geometry,
    shape: tuple[int, int] | None = None,
    *,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Blur a PAN-resolution image by the MS blur and sample it at the MS pixel centres.

    The Gaussian weights are centred on each MS pixel's exact position, which may fall between
    PAN pixels, so nothing is shifted. ``origin`` is the PAN position of the image's corner
    relative to the corner of the first MS pixel computed (for windows of a scene).
    """
    data = as_float_image(image)
    shape = shape or tuple(s // geometry.ratio for s in data.shape[:2])
    reach = int(np.ceil(TRUNCATE * geometry.sigma)) + 1

    def taps(count: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
        position = geometry.centres(count, axis) - origin[axis]
        index = np.rint(position).astype(int)[:, None] + np.arange(-reach, reach + 1)
        weights = np.exp(-((index - position[:, None]) ** 2) / (2.0 * geometry.sigma**2))
        return index, weights / weights.sum(axis=1, keepdims=True)

    return _both_axes(data, taps(shape[0], 0), taps(shape[1], 1))


@dataclass(frozen=True)
class BlurEstimate:
    """The blur between a PAN and an MS image (``sigma`` in PAN pixels) and how well it fits."""

    sigma: float
    gain: float  # the Gaussian's MTF at the MS Nyquist frequency
    explained: float  # R^2 of the degraded PAN as a weighted sum of the MS bands
    at_limit: bool  # the search hit its limit: the pair does not determine the blur


def estimate_blur(
    pan: np.ndarray, ms: np.ndarray, ratio: int, offset: tuple[float, float] = (0.0, 0.0)
) -> BlurEstimate:
    """Find the Gaussian blur that best turns the PAN into a weighted sum of the MS bands.

    Golden-section search on the fit's ``R^2``; a margin of two MS pixels is left out.
    """
    pan = as_float_image(pan)
    bands = as_float_image(ms)
    bands = bands if bands.ndim == 3 else bands[:, :, None]
    inner = (slice(2, -2), slice(2, -2))
    flat = bands[inner].reshape(-1, bands.shape[2])
    basis, _ = np.linalg.qr(np.column_stack([np.ones(len(flat)), flat - flat.mean(axis=0)]))

    def explained(sigma: float) -> float:
        low = degrade_to_ms(pan, Geometry(ratio, offset, sigma), bands.shape[:2])[inner].ravel()
        left = low - basis @ (basis.T @ low)
        return 1.0 - float(left @ left) / float(((low - low.mean()) ** 2).sum())

    low, high = (r * ratio for r in BLUR_RANGE)
    golden = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = high - golden * (high - low), low + golden * (high - low)
    at_a, at_b = explained(a), explained(b)
    while high - low > 1e-3 * ratio:
        if at_a > at_b:
            high, b, at_b = b, a, at_a
            a = high - golden * (high - low)
            at_a = explained(a)
        else:
            low, a, at_a = a, b, at_b
            b = low + golden * (high - low)
            at_b = explained(b)
    sigma = (low + high) / 2.0
    edge = 0.02 * ratio
    at_limit = sigma < BLUR_RANGE[0] * ratio + edge or sigma > BLUR_RANGE[1] * ratio - edge
    return BlurEstimate(sigma, nyquist_gain(sigma, ratio), explained(sigma), at_limit)
