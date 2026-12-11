r"""SIFT keypoints: OpenCV for production, own code for the stages, to see how it works.

SIFT (Lowe, 2004) finds blobs at every scale and describes them so that they can be matched
across rotation, zoom and illumination change:

1. **Gaussian scale space.** The image blurred by ``sigma * k^i`` (``k = 2^(1/s)``, ``s`` scales
   per octave), and halved in size every octave.
2. **Difference of Gaussians (DoG).** Adjacent blurred images subtracted: a band-pass that
   approximates the scale-normalized Laplacian of Gaussian, strongest on blobs of matching size.
3. **Extrema.** Pixels larger (or smaller) than their 26 neighbours in space and scale, above a
   contrast threshold: keypoints, each with a position and a scale.
4. **Orientation.** A 36-bin histogram of gradient directions around the keypoint (Gaussian
   window of 1.5 times its scale); its peak sets the keypoint's angle, so that the descriptor
   can be measured relative to it (rotation invariance).
5. **Descriptor.** 4 x 4 cells of 8-bin orientation histograms around the keypoint, rotated to
   its angle: 128 numbers, normalized (illumination invariance).

:func:`sift` runs OpenCV's implementation (with sub-pixel refinement, edge rejection and the
full descriptor). :func:`gaussian_scale_space`, :func:`difference_of_gaussians`,
:func:`scale_space_extrema` and :func:`orientation_histogram` compute stages 1 to 4 directly,
for display and teaching. Multi-band images are reduced to one band (the mean of the bands, each
scaled by its spread) and stretched to 8 bits for OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from ipstudio.core.validation import as_float_image
from ipstudio.features.edges import scaled_bands
from ipstudio.spatial.filters import gaussian_blur

__all__ = [
    "Keypoints",
    "difference_of_gaussians",
    "gaussian_scale_space",
    "orientation_histogram",
    "scale_space_extrema",
    "sift",
    "to_uint8",
]


def _single_band(image: np.ndarray) -> np.ndarray:
    data = as_float_image(image)
    return data if data.ndim == 2 else scaled_bands(data).mean(axis=2)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """One band stretched between its 1st and 99th percentiles to 8 bits (OpenCV's input)."""
    band = _single_band(image)
    low, high = np.percentile(band, [1, 99])
    scaled = np.clip((band - low) / ((high - low) or 1.0), 0.0, 1.0)
    return np.round(scaled * 255).astype(np.uint8)


@dataclass(frozen=True)
class Keypoints:
    """SIFT keypoints: ``xy`` as ``(column, row)``, scale (diameter, pixels), angle (degrees)."""

    xy: np.ndarray
    size: np.ndarray
    angle: np.ndarray
    response: np.ndarray
    descriptors: np.ndarray

    def __len__(self) -> int:
        return len(self.xy)


def sift(image: np.ndarray, max_features: int = 0, contrast_threshold: float = 0.04) -> Keypoints:
    """Detect and describe SIFT keypoints with OpenCV (``max_features`` 0: all of them)."""
    detector = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=contrast_threshold)
    found, descriptors = detector.detectAndCompute(to_uint8(image), None)
    if not found:
        return Keypoints(
            np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros((0, 128), np.float32)
        )
    return Keypoints(
        xy=np.array([k.pt for k in found], dtype=np.float64),
        size=np.array([k.size for k in found]),
        angle=np.array([k.angle for k in found]),
        response=np.array([k.response for k in found]),
        descriptors=descriptors,
    )


def gaussian_scale_space(
    image: np.ndarray,
    octaves: int = 4,
    scales: int = 3,
    sigma: float = 1.6,
    assumed_blur: float = 0.5,
) -> list[list[np.ndarray]]:
    """Blurred images, ``scales + 3`` per octave, each octave half the size of the previous.

    The image (scaled to ``[0, 1]``) is taken to carry a blur of ``assumed_blur`` already, so the
    first level is blurred by ``sqrt(sigma^2 - assumed_blur^2)``; each next level adds the blur
    that takes it from ``sigma k^i`` to ``sigma k^(i+1)``.
    """
    band = _single_band(image)
    low, high = band.min(), band.max()
    current = (band - low) / ((high - low) or 1.0)
    current = gaussian_blur(current, np.sqrt(max(sigma**2 - assumed_blur**2, 0.01)))
    k = 2.0 ** (1.0 / scales)
    pyramid = []
    for _ in range(octaves):
        if min(current.shape) < 8:
            break
        octave = [current]
        for i in range(1, scales + 3):
            previous, target = sigma * k ** (i - 1), sigma * k**i
            octave.append(gaussian_blur(octave[-1], np.sqrt(target**2 - previous**2)))
        pyramid.append(octave)
        current = octave[scales][::2, ::2]  # blur 2 sigma: the next octave's first level
    return pyramid


def difference_of_gaussians(pyramid: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Per octave, the ``(scales + 2, height, width)`` stack of adjacent differences."""
    return [np.stack([b - a for a, b in pairwise(o)]) for o in pyramid]


def scale_space_extrema(
    dog: list[np.ndarray],
    sigma: float = 1.6,
    scales: int = 3,
    threshold: float = 0.03,
    border: int = 5,
) -> np.ndarray:
    """Keypoints as rows ``(row, col, sigma)`` in the original image's pixels.

    A keypoint is a maximum or minimum among its 26 neighbours in space and scale, with
    ``|DoG| > threshold / scales`` (Lowe's contrast threshold, the image scaled to ``[0, 1]``).
    """
    found = []
    k = 2.0 ** (1.0 / scales)
    for octave, stack in enumerate(dog):
        peak = (stack == maximum_filter(stack, size=3)) | (stack == minimum_filter(stack, size=3))
        strong = np.abs(stack) > threshold / scales
        candidates = peak & strong
        candidates[0] = candidates[-1] = False  # need a scale above and below
        candidates[:, :border] = candidates[:, -border:] = False
        candidates[:, :, :border] = candidates[:, :, -border:] = False
        for level, row, col in zip(*np.nonzero(candidates), strict=True):
            factor = 2**octave
            found.append((row * factor, col * factor, sigma * k**level * factor))
    return np.array(found, dtype=np.float64).reshape(-1, 3)


def orientation_histogram(
    image: np.ndarray, row: float, col: float, sigma: float, bins: int = 36
) -> np.ndarray:
    """Gradient-direction histogram around a keypoint (weights: magnitude x Gaussian 1.5 sigma).

    Bin ``i`` covers ``[i, i + 1) * 360 / bins`` degrees, measured counter-clockwise from the
    x axis with y up (rows grow downwards, so the row gradient is negated).
    """
    band = _single_band(image)
    window = 1.5 * sigma
    radius = round(3 * window)
    r0, c0 = round(row), round(col)
    rows = slice(max(r0 - radius, 1), min(r0 + radius + 1, band.shape[0] - 1))
    cols = slice(max(c0 - radius, 1), min(c0 + radius + 1, band.shape[1] - 1))
    rr, cc = np.mgrid[rows, cols]
    dx = band[rr, cc + 1] - band[rr, cc - 1]
    dy = band[rr - 1, cc] - band[rr + 1, cc]
    weight = np.hypot(dx, dy) * np.exp(-((rr - row) ** 2 + (cc - col) ** 2) / (2 * window**2))
    angle = np.rad2deg(np.arctan2(dy, dx)) % 360.0
    index = np.minimum((angle / (360.0 / bins)).astype(int), bins - 1)
    return np.bincount(index.ravel(), weights=weight.ravel(), minlength=bins)
