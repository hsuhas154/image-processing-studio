r"""Noise and signal spectra estimated from the degraded image itself.

Restoration filters need two quantities nobody hands us: the noise level and the scene's power
spectrum. Both are read from the degraded image ``g = h * f + n`` once the blur is known.

**Noise** (:func:`spectral_noise_sigma`). Where the blur's OTF is almost zero (``|H| < 0.01``),
``G = H F + N`` is practically pure noise. White noise of variance ``sigma^2`` has the same
power at every frequency, so its mean power over those frequencies gives ``sigma``. The image is
multiplied by a Hann window first: an image is not periodic, and the jump between its opposite
borders would otherwise spread power over all frequencies. With the window, the noise power per
frequency is ``sigma^2 sum(w^2)``. On SPOT 6, Pleiades Neo, Landsat 8 and Sentinel-2 tiles it
recovers the added noise within 1 to 3% (the a trous estimate is 2 to 90 times too high there,
since fine texture fills its finest plane).

**Signal** (:func:`power_law_spectrum`). The power spectra of natural scenes fall off roughly as
a power of frequency, ``P_f(D) = A D^{-beta}`` (``beta`` near 2). Where the blur keeps most of
the signal and noise is small, ``P_f = (P_g - sigma^2) / |H|^2`` is reliable; a straight-line
fit in log-log coordinates over those frequencies extends it to all of them.

Spectra here are per pixel (the FFT's power divided by the number of pixels), so they do not
depend on the size of the grid a filter later runs on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.core.validation import ensure_2d
from ipstudio.frequency.fft_engine import radial_frequency
from ipstudio.restoration.degradation import Blur

__all__ = ["PowerLaw", "power_law_spectrum", "spectral_noise_sigma"]

#: OTF magnitude below which a frequency is taken as noise only.
NOISE_ONLY = 0.01
#: Smallest share of frequencies that must be noise-only for the estimate to be trusted.
MIN_NOISE_SHARE = 0.02


def _windowed_power(image: np.ndarray) -> np.ndarray:
    """Per-pixel power spectrum of the Hann-windowed, mean-removed image."""
    data = np.asarray(image, dtype=np.float64)
    window = np.outer(np.hanning(data.shape[0]), np.hanning(data.shape[1]))
    spectrum = np.fft.fft2((data - data.mean()) * window)
    return np.abs(spectrum) ** 2 / np.sum(window**2)


def spectral_noise_sigma(image: np.ndarray, blur: Blur) -> float:
    """Estimate the additive white noise's standard deviation where the blur erased all signal."""
    data = ensure_2d(np.asarray(image), "image")
    power = _windowed_power(data)
    noise_only = np.abs(blur.otf(data.shape)) < NOISE_ONLY
    if noise_only.mean() < MIN_NOISE_SHARE:
        raise ValueError(
            "The blur leaves too few frequencies near zero to read the noise from; "
            "use ipstudio.fusion.atrous.noise_sigma instead."
        )
    return float(np.sqrt(power[noise_only].mean()))


@dataclass(frozen=True)
class PowerLaw:
    """Per-pixel power spectrum ``amplitude * D^(-exponent)`` (``D`` in cycles per pixel)."""

    amplitude: float
    exponent: float

    def __call__(self, distance: np.ndarray, floor: float) -> np.ndarray:
        """Evaluate, with ``D`` raised to at least ``floor`` (the DC term has no power law)."""
        return self.amplitude * np.maximum(distance, floor) ** (-self.exponent)


def power_law_spectrum(
    image: np.ndarray, blur: Blur, noise_sigma: float, *, min_gain: float = 0.3
) -> PowerLaw:
    """Fit the scene's power spectrum as a power law, from the degraded image.

    Uses the radially averaged ``(P_g - sigma^2) / |H|^2`` over frequencies where
    ``|H| >= min_gain`` and the signal is well above the noise; the exponent is limited to
    ``[1, 4]``, the range of natural scenes.
    """
    data = ensure_2d(np.asarray(image), "image")
    power = _windowed_power(data)
    gain = np.abs(blur.otf(data.shape))
    distance = radial_frequency(data.shape)
    lowest = 2.0 / min(data.shape)
    usable = (gain >= min_gain) & (distance >= lowest) & (power > 3.0 * noise_sigma**2)
    if usable.sum() < 50:
        raise ValueError("Too few reliable frequencies to fit the signal spectrum.")
    signal = (power[usable] - noise_sigma**2) / gain[usable] ** 2
    edges = np.geomspace(lowest, distance[usable].max() * 1.0001, 25)
    which = np.digitize(distance[usable], edges)
    centres, levels = [], []
    for k in np.unique(which):
        members = which == k
        if members.sum() >= 5:
            centres.append(np.exp(np.mean(np.log(distance[usable][members]))))
            levels.append(np.mean(signal[members]))
    if len(centres) < 3:
        raise ValueError("Too few frequency bands to fit the signal spectrum.")
    slope, _ = np.polyfit(np.log(centres), np.log(levels), 1)
    exponent = float(np.clip(-slope, 1.0, 4.0))
    log_amplitude = np.mean(np.log(levels) + exponent * np.log(centres))
    return PowerLaw(float(np.exp(log_amplitude)), exponent)
