r"""Edge detection: gradient operators, the multi-band gradient, Laplacian of Gaussian, Canny.

**Gradients.** Sobel, Prewitt and Scharr kernels estimate the derivatives ``g_x`` (along
columns) and ``g_y`` (along rows, downwards); the gradient magnitude ``sqrt(g_x^2 + g_y^2)``
is large across edges and its direction points across them.

**Several bands** (multispectral, true colour). Averaging the bands first can cancel an edge
that is bright in one band and dark in another (vegetation against soil in red and NIR).
Di Zenzo's multi-channel gradient sums the bands' structure tensors instead,

.. math::

    J = \sum_k \begin{pmatrix} g_{x,k}^2 & g_{x,k} g_{y,k} \\
                              g_{x,k} g_{y,k} & g_{y,k}^2 \end{pmatrix},

and takes the square root of its largest eigenvalue as the magnitude and its eigenvector as
the direction: the direction of greatest change over all bands. For one band it is exactly
the ordinary gradient. Bands are scaled by their 2 to 98 percentile spread first, so that a
band is not weighted by its units.

**Laplacian of Gaussian** (Marr and Hildreth). The image smoothed by a Gaussian of width
``sigma`` and differentiated twice; edges lie on its zero crossings.

**Canny.** Gaussian smoothing; gradient; non-maximum suppression (a pixel survives only if
its magnitude is at least that of its two neighbours across the edge, interpolated along the
gradient direction), which thins edges to one pixel; hysteresis (pixels above a high threshold
start edges, which extend through connected pixels above a low threshold).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.ndimage import label, map_coordinates

from ipstudio.core.validation import as_float_image
from ipstudio.spatial.convolution import correlate
from ipstudio.spatial.filters import gaussian_blur, gaussian_radius

__all__ = [
    "OPERATORS",
    "canny",
    "gradient",
    "laplacian_of_gaussian",
    "scaled_bands",
    "zero_crossings",
]

#: Derivative kernels along x (columns): smoothing across times a central difference along.
OPERATORS = {
    "sobel": np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0,
    "prewitt": np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]) / 6.0,
    "scharr": np.array([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]]) / 32.0,
}

Operator = Literal["sobel", "prewitt", "scharr"]


def scaled_bands(data: np.ndarray) -> np.ndarray:
    """Return the bands last, each scaled by its 2 to 98 percentile spread if there are several.

    Without the scaling, a band would weigh in a multi-band gradient by its units (SWIR
    reflectance counts against blue digital numbers, for example).
    """
    if data.ndim == 2:
        return data[:, :, None]
    if data.shape[2] == 1:
        return data
    low, high = np.percentile(data, [2, 98], axis=(0, 1))
    return data / np.where(high > low, high - low, 1.0)


def gradient(image: np.ndarray, operator: Operator = "sobel") -> tuple[np.ndarray, np.ndarray]:
    """Return the gradient magnitude and direction (radians, of the steepest increase).

    Multi-band images use Di Zenzo's gradient, whose direction has no sign (modulo pi).
    """
    if operator not in OPERATORS:
        raise ValueError(f"operator must be one of {sorted(OPERATORS)}; got {operator!r}.")
    data = as_float_image(image)
    kernel = OPERATORS[operator]
    bands = scaled_bands(data)
    gx = correlate(bands, kernel, mode="symmetric", method="direct")
    gy = correlate(bands, kernel.T, mode="symmetric", method="direct")
    if bands.shape[2] == 1:
        gx, gy = gx[:, :, 0], gy[:, :, 0]
        return np.hypot(gx, gy), np.arctan2(gy, gx)
    jxx, jyy, jxy = (gx * gx).sum(axis=2), (gy * gy).sum(axis=2), (gx * gy).sum(axis=2)
    half_difference = (jxx - jyy) / 2.0
    largest = (jxx + jyy) / 2.0 + np.sqrt(half_difference**2 + jxy**2)
    return np.sqrt(largest), 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)


def _second_derivative_kernel(sigma: float, truncate: float) -> tuple[np.ndarray, np.ndarray]:
    radius = gaussian_radius(sigma, truncate)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * x * x / sigma**2)
    weights /= weights.sum()
    return weights, weights * (x * x / sigma**4 - 1.0 / sigma**2)


def laplacian_of_gaussian(image: np.ndarray, sigma: float, truncate: float = 4.0) -> np.ndarray:
    """``d^2/dx^2 + d^2/dy^2`` of the Gaussian-smoothed image, per band (separable kernels)."""
    data = as_float_image(image)
    smooth, second = _second_derivative_kernel(sigma, truncate)
    along_x = correlate(data, np.outer(smooth, second), mode="symmetric")
    along_y = correlate(data, np.outer(second, smooth), mode="symmetric")
    return along_x + along_y


def zero_crossings(response: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Pixels where a single-band response changes sign towards a right or lower neighbour.

    A crossing counts if the step across it exceeds ``threshold`` times the response's
    largest magnitude (weak crossings are noise); of the two pixels, the one nearer zero is
    marked.
    """
    data = np.asarray(response, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("zero_crossings needs a single-band response.")
    edges = np.zeros(data.shape, dtype=bool)
    floor = threshold * np.abs(data).max()
    for axis in (0, 1):
        a = data[:-1, :] if axis == 0 else data[:, :-1]
        b = data[1:, :] if axis == 0 else data[:, 1:]
        crossing = (np.sign(a) != np.sign(b)) & (np.abs(a - b) > floor)
        first = crossing & (np.abs(a) <= np.abs(b))
        second = crossing & ~first
        if axis == 0:
            edges[:-1, :] |= first
            edges[1:, :] |= second
        else:
            edges[:, :-1] |= first
            edges[:, 1:] |= second
    return edges


def _non_maximum_suppression(magnitude: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Keep pixels at least as strong as both neighbours across the edge (bilinear samples)."""
    rows, cols = np.mgrid[0 : magnitude.shape[0], 0 : magnitude.shape[1]].astype(np.float64)
    dx, dy = np.cos(direction), np.sin(direction)
    ahead = map_coordinates(magnitude, [rows + dy, cols + dx], order=1, mode="nearest")
    behind = map_coordinates(magnitude, [rows - dy, cols - dx], order=1, mode="nearest")
    # Strictly above one neighbour and at least equal to the other: an edge centred between
    # two pixels gives both the same magnitude, and only one of them may survive.
    keep = (magnitude >= ahead) & (magnitude > behind) & (magnitude > 0)
    keep[0, :] = keep[-1, :] = keep[:, 0] = keep[:, -1] = False
    return keep


def canny(
    image: np.ndarray,
    sigma: float = 1.0,
    low: float = 0.7,
    high: float = 0.9,
    *,
    quantiles: bool = True,
    operator: Operator = "sobel",
) -> np.ndarray:
    """Canny edges of a single- or multi-band image (one-pixel-wide boolean map).

    ``low`` and ``high`` are quantiles of the gradient magnitude by default (``0.9``: the
    strongest 10% of pixels start edges), which makes the thresholds independent of the data's
    units and bit depth; with ``quantiles=False`` they are magnitudes.
    """
    if not low <= high:
        raise ValueError(f"low ({low}) must not exceed high ({high}).")
    data = as_float_image(image)
    smoothed = gaussian_blur(data, sigma) if sigma > 0 else data
    magnitude, direction = gradient(smoothed, operator)
    if quantiles:
        if not 0.0 <= low <= 1.0 or not 0.0 <= high <= 1.0:
            raise ValueError("Quantile thresholds must lie in [0, 1].")
        low, high = np.quantile(magnitude, [low, high])
    thin = _non_maximum_suppression(magnitude, direction)
    candidates = thin & (magnitude >= low)
    components, count = label(candidates, structure=np.ones((3, 3)))
    if count == 0:
        return candidates
    strong = np.zeros(count + 1, dtype=bool)
    strong[np.unique(components[candidates & (magnitude >= high)])] = True
    strong[0] = False
    return strong[components]
