r"""Inverse filtering: undo a known blur by dividing by its OTF, and why that fails with noise.

With ``G = H F + N`` (the degradation model), dividing by ``H`` gives

.. math:: \hat F = \frac{G}{H} = F + \frac{N}{H}.

Without noise the scene is recovered exactly wherever ``H`` is not zero. With any noise, the
term ``N / H`` explodes where ``|H|`` is small: a Gaussian blur's OTF falls towards zero at high
frequencies, a defocus disk's has rings of exact zeros, and there the noise is multiplied by
thousands. Two classic remedies, both crude next to the Wiener filter:

* **thresholded (pseudo-) inverse:** divide only where ``|H| > epsilon`` and set the rest to 0;
* **radially limited inverse:** multiply ``1 / H`` by a Butterworth low-pass of cutoff ``D0``, so
  the frequencies where ``|H|`` is small (and noise dominates) are rolled off smoothly.

All three are transfer functions applied in the frequency domain
(:func:`ipstudio.frequency.frequency_filters.apply_transfer`). For an image blurred with
circular convolution (``degrade(..., boundary="wrap")``) use ``pad=0``, which keeps the
transform exactly circular; for real images the default prepares the borders
(:mod:`ipstudio.restoration.boundaries`).
"""

from __future__ import annotations

import numpy as np

from ipstudio.frequency.fft_engine import radial_frequency
from ipstudio.frequency.frequency_filters import apply_transfer
from ipstudio.restoration.boundaries import restore_with_borders
from ipstudio.restoration.degradation import Blur

__all__ = ["inverse_filter", "inverse_transfer"]

#: |H| below this is treated as zero by the naive inverse (it would only divide rounding noise).
TINY = 1e-12


def inverse_transfer(
    otf: np.ndarray,
    *,
    threshold: float = 0.0,
    cutoff: float | None = None,
    order: int = 10,
    distance: np.ndarray | None = None,
) -> np.ndarray:
    """Restoration transfer ``1 / H``, thresholded and optionally radially limited.

    Parameters
    ----------
    otf : np.ndarray
        The blur's OTF ``H`` on an unshifted FFT grid.
    threshold : float
        Frequencies with ``|H| <= threshold`` are set to 0 (``0``: the naive inverse, which only
        skips exact zeros).
    cutoff : float, optional
        Butterworth cutoff ``D0`` in cycles per pixel for the radially limited inverse.
    order : int
        Butterworth order (high: close to an ideal cut).
    distance : np.ndarray, optional
        ``D(u, v)`` on the same grid as ``otf``; required with ``cutoff``.
    """
    if threshold < 0:
        raise ValueError(f"threshold must be non-negative; got {threshold}.")
    magnitude = np.abs(otf)
    usable = magnitude > max(threshold, TINY)
    result = np.zeros_like(otf, dtype=np.result_type(otf, np.float64))
    result[usable] = 1.0 / otf[usable]
    if cutoff is not None:
        if cutoff <= 0:
            raise ValueError(f"cutoff must be positive; got {cutoff}.")
        if distance is None:
            raise ValueError("distance is required with cutoff.")
        result *= 1.0 / (1.0 + (distance / cutoff) ** (2 * order))
    return result


def inverse_filter(
    image: np.ndarray,
    blur: Blur,
    *,
    threshold: float = 0.0,
    cutoff: float | None = None,
    order: int = 10,
    pad: int | None = None,
) -> np.ndarray:
    """Restore ``image`` blurred by ``blur`` with the (thresholded, radially limited) inverse.

    By default the borders are handled for the blur (mirror padding, or the periodic-plus-smooth
    split for a directional blur: :mod:`ipstudio.restoration.boundaries`); ``pad`` sets a mirror
    padding instead,
    ``0`` for an image degraded with circular convolution. See :func:`inverse_transfer` for the
    options.
    """

    def transfer(shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        distance = radial_frequency(shape, half=half) if cutoff is not None else None
        return inverse_transfer(
            blur.otf(shape, half=half),
            threshold=threshold,
            cutoff=cutoff,
            order=order,
            distance=distance,
        )

    if pad is None:
        return restore_with_borders(
            image, blur, lambda data, p: apply_transfer(data, transfer, pad=p)
        )
    return apply_transfer(image, transfer, pad=pad)
