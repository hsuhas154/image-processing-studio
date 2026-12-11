r"""Corner detection: the structure tensor, Harris and Shi-Tomasi.

At a corner the image changes whichever way one moves; along an edge, only across it. The
structure tensor measures this: with the gradients ``g_x, g_y`` and a Gaussian window ``w`` of
width ``sigma``,

.. math::

    M = w * \begin{pmatrix} g_x^2 & g_x g_y \\ g_x g_y & g_y^2 \end{pmatrix},
    \qquad \lambda_1 \ge \lambda_2 \ \text{its eigenvalues}.

Flat area: both eigenvalues small. Edge: one large, one small. Corner: both large.

* **Harris**: ``R = det M - k (trace M)^2 = \lambda_1 \lambda_2 - k (\lambda_1 + \lambda_2)^2``,
  positive at corners, negative along edges (``k`` about 0.04 to 0.06).
* **Shi-Tomasi**: ``R = \lambda_2``, the smaller eigenvalue: a corner is where even the weakest
  direction of change is strong.

Several bands (MS, true colour) sum their tensors (Di Zenzo), each band scaled by its 2 to 98
percentile spread, as for edges. Corners are the local maxima of the response, strongest first,
at least ``min_distance`` pixels apart.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter

from ipstudio.core.validation import as_float_image
from ipstudio.features.edges import OPERATORS, scaled_bands
from ipstudio.spatial.convolution import correlate
from ipstudio.spatial.filters import gaussian_blur

__all__ = [
    "corner_peaks",
    "harris",
    "harris_response",
    "shi_tomasi",
    "shi_tomasi_response",
    "structure_tensor",
]


def structure_tensor(
    image: np.ndarray, sigma: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(M_xx, M_xy, M_yy)``: Sobel gradients' products, Gaussian-weighted, bands summed."""
    bands = scaled_bands(as_float_image(image))
    kernel = OPERATORS["sobel"]
    gx = correlate(bands, kernel, mode="symmetric", method="direct")
    gy = correlate(bands, kernel.T, mode="symmetric", method="direct")

    def window(product: np.ndarray) -> np.ndarray:
        return gaussian_blur(product.sum(axis=2), sigma)

    return window(gx * gx), window(gx * gy), window(gy * gy)


def harris_response(image: np.ndarray, sigma: float = 1.0, k: float = 0.05) -> np.ndarray:
    """Harris measure ``det M - k (trace M)^2`` at every pixel."""
    xx, xy, yy = structure_tensor(image, sigma)
    return xx * yy - xy * xy - k * (xx + yy) ** 2


def shi_tomasi_response(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Smaller eigenvalue of the structure tensor at every pixel."""
    xx, xy, yy = structure_tensor(image, sigma)
    return (xx + yy) / 2.0 - np.sqrt(((xx - yy) / 2.0) ** 2 + xy * xy)


def corner_peaks(
    response: np.ndarray,
    *,
    min_distance: int = 3,
    threshold_rel: float = 0.01,
    max_corners: int | None = None,
    border: int | None = None,
) -> np.ndarray:
    """``(row, col)`` of the response's local maxima, strongest first.

    A peak is the largest value within ``min_distance`` pixels, above ``threshold_rel`` times
    the largest response, and at least ``border`` pixels (default ``min_distance``) from the
    edges of the image. Peaks closer than ``min_distance`` to a stronger kept peak are dropped.
    """
    data = np.asarray(response, dtype=np.float64)
    size = 2 * min_distance + 1
    local_max = data == maximum_filter(data, size=size, mode="nearest")
    candidates = local_max & (data > threshold_rel * data.max()) & (data > 0)
    border = min_distance if border is None else border
    if border:
        candidates[:border, :] = candidates[-border:, :] = False
        candidates[:, :border] = candidates[:, -border:] = False
    rows, cols = np.nonzero(candidates)
    order = np.argsort(-data[rows, cols], kind="stable")
    rows, cols = rows[order], cols[order]
    occupied = np.zeros(data.shape, dtype=bool)
    kept = []
    for r, c in zip(rows, cols, strict=True):
        if occupied[r, c]:
            continue
        kept.append((r, c))
        occupied[
            max(0, r - min_distance) : r + min_distance + 1,
            max(0, c - min_distance) : c + min_distance + 1,
        ] = True
        if max_corners is not None and len(kept) == max_corners:
            break
    return np.array(kept, dtype=int).reshape(-1, 2)


def harris(image: np.ndarray, sigma: float = 1.0, k: float = 0.05, **peaks) -> np.ndarray:
    """Harris corners ``(row, col)``, strongest first (see :func:`corner_peaks`)."""
    return corner_peaks(harris_response(image, sigma, k), **peaks)


def shi_tomasi(image: np.ndarray, sigma: float = 1.0, **peaks) -> np.ndarray:
    """Shi-Tomasi corners ``(row, col)``, strongest first (see :func:`corner_peaks`)."""
    return corner_peaks(shi_tomasi_response(image, sigma), **peaks)
