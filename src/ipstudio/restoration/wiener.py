r"""Wiener filtering and constrained least squares: inverse filtering that respects the noise.

**Wiener** (minimum mean squared error). For ``G = H F + N`` with noise and signal of power
spectra ``P_n`` and ``P_f``,

.. math:: W = \frac{H^*}{|H|^2 + P_n / P_f}.

Where the signal dominates (``P_n / P_f`` small) ``W`` is the inverse ``1 / H``; where the noise
dominates ``W`` falls to 0 instead of exploding. Three ways to supply the noise-to-signal ratio:

* a constant ``K`` (the textbook approximation, tuned by hand or set to ``sigma^2 / var(f)``);
* known spectra (the ideal case, for studies: the true scene's spectrum);
* automatic: the noise read from the frequencies the blur erased and the scene's spectrum
  fitted as a power law (:mod:`ipstudio.restoration.noise`). Nothing is tuned.

As ``K -> 0`` the Wiener filter becomes the inverse filter.

**Constrained least squares** (Hunt; Gonzalez and Woods). Among all estimates whose residual
matches the noise, ``||g - h * f_hat||^2 = ||n||^2``, take the smoothest, measured by the energy
of the Laplacian ``p``:

.. math:: \hat F = \frac{H^*}{|H|^2 + \gamma |P|^2} \, G,

with ``gamma`` found by bisection so that the residual equals the noise. It needs only the noise
level, not the signal spectrum.

All filters are transfer functions applied with the frequency module's ``apply_transfer`` (real
FFT). By default the borders are handled for the blur (mirror padding, or the periodic-plus-
smooth split for a directional blur, see :mod:`ipstudio.restoration.boundaries`); ``pad=0``
keeps an image blurred with circular convolution exactly circular.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.frequency.fft_engine import radial_frequency
from ipstudio.frequency.frequency_filters import apply_transfer
from ipstudio.restoration.boundaries import periodic_smooth, restore_with_borders
from ipstudio.restoration.degradation import Blur
from ipstudio.restoration.noise import PowerLaw, power_law_spectrum, spectral_noise_sigma

__all__ = [
    "ClsResult",
    "constrained_least_squares",
    "laplacian_otf",
    "wiener_filter",
    "wiener_transfer",
]


def wiener_transfer(otf: np.ndarray, nsr: float | np.ndarray) -> np.ndarray:
    """Return the Wiener transfer ``conj(H) / (|H|^2 + NSR)``.

    ``NSR`` is a constant or one value per frequency.
    """
    nsr = np.asarray(nsr, dtype=np.float64)
    if np.any(nsr < 0):
        raise ValueError("The noise-to-signal ratio must be non-negative.")
    magnitude2 = np.abs(otf) ** 2
    denominator = magnitude2 + nsr
    result = np.zeros_like(otf, dtype=np.result_type(otf, np.float64))
    nonzero = denominator > 0
    result[nonzero] = np.conj(otf[nonzero]) / denominator[nonzero]
    return result


def wiener_filter(
    image: np.ndarray,
    blur: Blur,
    *,
    k: float | None = None,
    signal_spectrum: PowerLaw | np.ndarray | None = None,
    noise_sigma: float | None = None,
    pad: int | None = None,
) -> np.ndarray:
    """Restore ``image`` with a Wiener filter (single band).

    Parameters
    ----------
    k : float, optional
        Constant noise-to-signal ratio. When given, the spectra are not used.
    signal_spectrum : PowerLaw or np.ndarray, optional
        The scene's per-pixel power spectrum: a fitted power law, or an array on the image's
        own FFT grid (known spectra, ``|FFT(f)|^2 / pixels`` of the scene including its mean,
        or the mean is lost; requires ``pad=0``). Fitted from the image by default.
    noise_sigma : float, optional
        Noise standard deviation; read from the image's noise-only frequencies by default.
    pad : int, optional
        Reflect padding; defaults to the blur's reach.
    """

    def apply(transfer) -> np.ndarray:
        if pad is None:
            return restore_with_borders(
                image, blur, lambda data, p: apply_transfer(data, transfer, pad=p)
            )
        return apply_transfer(image, transfer, pad=pad)

    if k is not None:
        if k < 0:
            raise ValueError(f"k must be non-negative; got {k}.")

        def transfer(shape, *, half=False):
            return wiener_transfer(blur.otf(shape, half=half), k)

        return apply(transfer)

    if noise_sigma is None:
        noise_sigma = spectral_noise_sigma(image, blur)
    if signal_spectrum is None:
        signal_spectrum = power_law_spectrum(image, blur, noise_sigma)
    if isinstance(signal_spectrum, np.ndarray):
        if pad != 0 or signal_spectrum.shape != np.shape(image)[:2]:
            raise ValueError("A spectrum array needs pad=0 and the image's own shape.")
        known = signal_spectrum

        def transfer(shape, *, half=False):
            psd = known[:, : shape[1] // 2 + 1] if half else known
            nsr = noise_sigma**2 / np.maximum(psd, 1e-30)
            return wiener_transfer(blur.otf(shape, half=half), nsr)

        return apply_transfer(image, transfer, pad=0)

    model = signal_spectrum

    def transfer(shape, *, half=False):
        distance = radial_frequency(shape, half=half)
        psd = model(distance, floor=1.0 / max(shape))
        return wiener_transfer(blur.otf(shape, half=half), noise_sigma**2 / psd)

    return apply(transfer)


def laplacian_otf(shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
    """OTF of the 4-neighbour Laplacian: ``2 cos(2 pi fu) + 2 cos(2 pi fv) - 4``."""
    fv = np.fft.fftfreq(shape[0])[:, None]
    fu = (np.fft.rfftfreq(shape[1]) if half else np.fft.fftfreq(shape[1]))[None, :]
    return 2.0 * np.cos(2 * np.pi * fu) + 2.0 * np.cos(2 * np.pi * fv) - 4.0


@dataclass(frozen=True)
class ClsResult:
    """Constrained least squares estimate and the regularization that met the constraint."""

    image: np.ndarray
    gamma: float
    noise_sigma: float


def _cls_transfer(otf: np.ndarray, penalty: np.ndarray, gamma: float) -> np.ndarray:
    return np.conj(otf) / (np.abs(otf) ** 2 + gamma * np.abs(penalty) ** 2 + 1e-300)


def constrained_least_squares(
    image: np.ndarray,
    blur: Blur,
    *,
    gamma: float | None = None,
    noise_sigma: float | None = None,
    pad: int | None = None,
) -> ClsResult:
    """Restore ``image`` (single band) by constrained least squares.

    Without ``gamma``, it is chosen so that the mean squared residual ``g - h * f_hat`` equals
    the noise variance (the residual grows with ``gamma``, so a bisection on ``log gamma``
    finds it; the search uses the image's own circular spectrum).
    """
    data = np.asarray(image, dtype=np.float64)
    if noise_sigma is None:
        noise_sigma = spectral_noise_sigma(data, blur)
    if gamma is None:
        # The residual is measured on the circular model. For a non-periodic image (default
        # borders) the jump between opposite borders would count as residual, push gamma down
        # and leave the estimate under-regularized, so its periodic component is used.
        source = periodic_smooth(data)[0] if pad is None else data
        spectrum = np.fft.fft2(source - source.mean())
        otf = blur.otf(data.shape)
        penalty = laplacian_otf(data.shape)
        target = noise_sigma**2

        def residual(g: float) -> float:
            remaining = spectrum * (1.0 - otf * _cls_transfer(otf, penalty, g))
            return float(np.sum(np.abs(remaining) ** 2) / data.size**2)

        low, high = -12.0, 6.0
        if residual(10**low) > target:
            gamma = 10**low  # even the inverse leaves more residual than the noise
        else:
            for _ in range(60):
                middle = (low + high) / 2
                low, high = (middle, high) if residual(10**middle) < target else (low, middle)
            gamma = 10 ** ((low + high) / 2)

    chosen = float(gamma)

    def transfer(shape, *, half=False):
        return _cls_transfer(blur.otf(shape, half=half), laplacian_otf(shape, half=half), chosen)

    if pad is None:
        restored = restore_with_borders(
            data, blur, lambda band, p: apply_transfer(band, transfer, pad=p)
        )
    else:
        restored = apply_transfer(data, transfer, pad=pad)
    return ClsResult(restored, chosen, float(noise_sigma))
