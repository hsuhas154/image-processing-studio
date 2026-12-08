r"""Spatial and frequency filtering compared: the same filter, two computations.

The Fourier transform of a Gaussian is a Gaussian. A spatial kernel
``e^{-r^2 / 2 sigma^2}`` (``r`` in pixels) has the transfer function
``e^{-2 pi^2 sigma^2 D^2}`` (``D`` in cycles per pixel), which is the frequency module's
``e^{-D^2 / 2 D_0^2}`` when

.. math::

    D_0 = \frac{1}{2 \pi \sigma} \quad \text{cycles per pixel}
    \qquad \left(\text{textbook index units: } D_0 = \frac{M}{2 \pi \sigma}\right).

A narrow spatial kernel is a wide frequency filter and the reverse. Computed both ways, the
results differ only by two small, explainable effects: the spatial kernel is truncated at
``truncate * sigma`` (the tail beyond ``4 sigma`` holds about ``6e-5`` of its mass) and, for
``sigma`` near 1 pixel, sampling the kernel on whole pixels no longer reproduces the continuous
Gaussian exactly. :func:`gaussian_agreement` measures this.

Which computation is faster depends on the kernel: direct correlation costs one pass over the
image per kernel tap (``k^2``, or ``2k`` for a separable kernel), the FFT a fixed cost of a few
transforms. The crossover is measured by ``scripts/benchmark_convolution.py``.
"""

from __future__ import annotations

import numpy as np

from ipstudio.frequency.frequency_filters import FilterSpec, apply_transfer
from ipstudio.spatial.filters import DEFAULT_TRUNCATE, gaussian_blur, gaussian_radius

__all__ = ["cutoff_to_sigma", "gaussian_agreement", "sigma_to_cutoff"]


def sigma_to_cutoff(sigma: float) -> float:
    """Frequency cutoff ``D0 = 1 / (2 pi sigma)`` (cycles per pixel) of a spatial Gaussian."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive; got {sigma}.")
    return 1.0 / (2.0 * np.pi * sigma)


def cutoff_to_sigma(cutoff: float) -> float:
    """Spatial width ``sigma = 1 / (2 pi D0)`` (pixels) of a frequency Gaussian."""
    if cutoff <= 0:
        raise ValueError(f"cutoff must be positive; got {cutoff}.")
    return 1.0 / (2.0 * np.pi * cutoff)


def gaussian_agreement(
    image: np.ndarray,
    sigma: float,
    *,
    boundary: str = "symmetric",
    truncate: float = DEFAULT_TRUNCATE,
) -> float:
    """Largest difference between spatial and frequency Gaussian smoothing, over the range.

    ``boundary="wrap"`` compares circular convolution with an unpadded FFT (both periodic);
    ``"symmetric"`` compares mirror padding in both (the frequency filter padded by the
    kernel radius). The result is relative to the image's value range.
    """
    data = np.asarray(image, dtype=np.float64)
    if boundary not in ("wrap", "symmetric"):
        raise ValueError(f"boundary must be 'wrap' or 'symmetric'; got {boundary!r}.")
    spatial = gaussian_blur(data, sigma, truncate=truncate, mode=boundary)
    transfer = FilterSpec("lowpass", "gaussian", sigma_to_cutoff(sigma)).transfer
    pad = 0 if boundary == "wrap" else gaussian_radius(sigma, truncate)
    frequency = apply_transfer(data, transfer, pad=pad)
    span = float(np.ptp(data)) or 1.0
    return float(np.abs(spatial - frequency).max() / span)
