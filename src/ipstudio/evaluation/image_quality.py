r"""Full-reference image-quality metrics: how close a processed image is to a reference.

Every metric compares a ``test`` image with a ``reference`` of the same shape (single band or
bands last; multi-band results average the bands).

* :func:`mse`, :func:`rmse`: mean squared error and its root, in the image's units.
* :func:`psnr`: peak signal-to-noise ratio,

  .. math:: \mathrm{PSNR} = 10 \log_{10} \frac{R^2}{\mathrm{MSE}} \ \text{dB},

  where ``R`` is the data range. ``R`` matters as much as the error: satellite data are stored
  in 16-bit integers but occupy far less (the SPOT 6 tile tops out at 6361), so measuring
  against 65535 would add about 20 dB. :func:`resolve_data_range` takes 255 for 8-bit data and
  otherwise an explicit range or the reference's own span, and reports which it used.
* :func:`ssim`: structural similarity (Wang et al., 2004), computed from Gaussian-weighted
  local statistics (``sigma`` 1.5, constants ``K1 = 0.01`` and ``K2 = 0.03``):

  .. math::

      \mathrm{SSIM} = \frac{(2 \mu_x \mu_y + C_1)(2 \sigma_{xy} + C_2)}
                           {(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)},
      \quad C_i = (K_i R)^2,

  the product of a luminance, a contrast and a structure comparison. Its mean excludes a
  border of the window's radius, as scikit-image does, against which the tests check it.
* :func:`edge_preservation_index`: correlation of the two images' Laplacians (1 when the
  fine structure is kept, lower when it is blurred away or replaced by noise).
* :func:`entropy`: Shannon entropy of one image's histogram, in bits (no reference needed).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.core.validation import ensure_same_shape
from ipstudio.spatial.filters import gaussian_blur, gaussian_radius, laplacian

__all__ = [
    "DataRange",
    "edge_preservation_index",
    "entropy",
    "mse",
    "psnr",
    "resolve_data_range",
    "rmse",
    "ssim",
    "ssim_map",
]

#: Gaussian window of SSIM (Wang et al., 2004): sigma 1.5 px, truncated at 3.5 sigma (11 x 11).
SSIM_SIGMA = 1.5
SSIM_TRUNCATE = 3.5
SSIM_K1, SSIM_K2 = 0.01, 0.03


@dataclass(frozen=True)
class DataRange:
    """The data range ``R`` a metric uses, and where it came from (for reports)."""

    value: float
    source: str  # "8-bit", "given" or "reference span"


def resolve_data_range(reference: np.ndarray, data_range: float | None = None) -> DataRange:
    """Choose the data range for PSNR and SSIM: given, 255 for 8-bit, else the reference span.

    The dtype's maximum is never used for wider types: 12-bit data stored in 16 bits would be
    measured against 65535 and look about 20 dB better than they are.
    """
    if data_range is not None:
        if not data_range > 0:
            raise ValueError(f"data_range must be positive; got {data_range}.")
        return DataRange(float(data_range), "given")
    reference = np.asarray(reference)
    if reference.dtype == np.uint8:
        return DataRange(255.0, "8-bit")
    span = float(np.ptp(reference))
    if span == 0:
        raise ValueError("The reference is constant: give data_range explicitly.")
    return DataRange(span, "reference span")


def _pair(reference: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference, test = np.asarray(reference), np.asarray(test)
    ensure_same_shape(reference, test, ("reference", "test"))
    if reference.ndim not in (2, 3):
        raise ValueError(f"Expected a 2-D or 3-D image; got {reference.ndim} dimensions.")
    return reference.astype(np.float64), test.astype(np.float64)


def mse(reference: np.ndarray, test: np.ndarray) -> float:
    """Mean squared error over all pixels and bands."""
    ref, tst = _pair(reference, test)
    return float(np.mean((ref - tst) ** 2))


def rmse(reference: np.ndarray, test: np.ndarray) -> float:
    """Root mean squared error, in the image's units."""
    return float(np.sqrt(mse(reference, test)))


def psnr(reference: np.ndarray, test: np.ndarray, data_range: float | None = None) -> float:
    """Peak signal-to-noise ratio in dB (``inf`` for identical images).

    ``data_range`` as in :func:`resolve_data_range`.
    """
    error = mse(reference, test)
    peak = resolve_data_range(reference, data_range).value
    return float("inf") if error == 0 else float(10.0 * np.log10(peak * peak / error))


def ssim_map(
    reference: np.ndarray, test: np.ndarray, data_range: float | None = None
) -> np.ndarray:
    """Local SSIM at every pixel (and band), from Gaussian-weighted statistics."""
    ref, tst = _pair(reference, test)
    peak = resolve_data_range(reference, data_range).value
    c1, c2 = (SSIM_K1 * peak) ** 2, (SSIM_K2 * peak) ** 2

    def local_mean(image: np.ndarray) -> np.ndarray:
        return gaussian_blur(image, SSIM_SIGMA, truncate=SSIM_TRUNCATE, mode="symmetric")

    mu_x, mu_y = local_mean(ref), local_mean(tst)
    # Population (weighted) moments: E[x^2] - mu^2, as in the original definition.
    var_x = local_mean(ref * ref) - mu_x * mu_x
    var_y = local_mean(tst * tst) - mu_y * mu_y
    cov = local_mean(ref * tst) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    return numerator / denominator


def ssim(reference: np.ndarray, test: np.ndarray, data_range: float | None = None) -> float:
    """Mean structural similarity (1 for identical images), bands averaged.

    The border of the window's radius is left out of the mean: there the local statistics
    lean on padded values.
    """
    local = ssim_map(reference, test, data_range)
    pad = gaussian_radius(SSIM_SIGMA, SSIM_TRUNCATE)
    height, width = local.shape[:2]
    if height <= 2 * pad or width <= 2 * pad:
        raise ValueError(f"SSIM needs an image larger than {2 * pad + 1} px on each side.")
    return float(np.mean(local[pad:-pad, pad:-pad]))


def edge_preservation_index(reference: np.ndarray, test: np.ndarray) -> float:
    """Correlation of the Laplacians of reference and test (1: fine structure kept).

    Blurring lowers it (edges spread out), and so does noise (new structure that the reference
    does not have); a contrast change alone does not.
    """
    ref, tst = _pair(reference, test)
    a = laplacian(ref).ravel()
    b = laplacian(tst).ravel()
    a, b = a - a.mean(), b - b.mean()
    norm = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if norm == 0:
        raise ValueError("An image has no structure (constant Laplacian).")
    return float(np.dot(a, b) / norm)


def entropy(image: np.ndarray, bins: int = 256) -> float:
    """Shannon entropy of the histogram, in bits per pixel (all bands pooled).

    Integer images get one bin per value; floating-point images ``bins`` equal bins over
    their range. A constant image has entropy 0; ``n`` equally likely levels give
    ``log2(n)``.
    """
    data = np.asarray(image)
    if data.size == 0:
        raise ValueError("The image is empty.")
    if np.issubdtype(data.dtype, np.integer):
        values = data.ravel().astype(np.int64)
        counts = np.bincount(values - values.min())
    else:
        counts, _ = np.histogram(data, bins=bins)
    p = counts[counts > 0] / data.size
    return float(-(p * np.log2(p)).sum())
