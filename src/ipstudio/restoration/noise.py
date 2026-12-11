r"""Noise and signal spectra estimated from the degraded image itself.

Restoration filters need two quantities nobody hands us: the noise level and the scene's power
spectrum. Both are read from the degraded image ``g = h * f + n`` once the blur is known.

**Noise** (:func:`spectral_noise_sigma`, :func:`patch_noise_sigma`). Where the blur's OTF is
almost zero (``|H| < 0.01``),
``G = H F + N`` is practically pure noise. White noise of variance ``sigma^2`` has the same
power at every frequency, so its mean power over those frequencies gives ``sigma``. The image is
multiplied by a Hann window first: an image is not periodic, and the jump between its opposite
borders would otherwise spread power over all frequencies. With the window, the noise power per
frequency is ``sigma^2 sum(w^2)``. On SPOT 6, Pleiades Neo, Landsat 8 and Sentinel-2 tiles it
recovers the added noise within 1 to 3% (the a trous estimate is 2 to 90 times too high there,
since fine texture fills its finest plane). A mild blur leaves no such frequencies; then the
noise comes from the least-textured image patches (:func:`patch_noise_sigma`). Fitting signal
and noise together as ``|H|^2 A D^(-beta) + sigma^2`` was tried and rejected: real tiles already
carry their own sensor's roll-off, not a pure power law, and the fit traded noise for slope.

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
from numpy.lib.stride_tricks import sliding_window_view

from ipstudio.core.validation import ensure_2d
from ipstudio.frequency.fft_engine import radial_frequency
from ipstudio.restoration.degradation import Blur
from ipstudio.spatial.filters import gaussian_blur

__all__ = ["PowerLaw", "patch_noise_sigma", "power_law_spectrum", "spectral_noise_sigma"]

#: OTF magnitude below which a frequency is taken as noise only.
NOISE_ONLY = 0.01
#: Smallest share of frequencies that must be noise-only for the estimate to be trusted.
MIN_NOISE_SHARE = 0.02
#: Gaussian width (pixels) of the smoothing used to rank patches by texture.
SELECTION_SMOOTHING = 5.0


def _windowed_power(image: np.ndarray) -> np.ndarray:
    """Per-pixel power spectrum of the Hann-windowed, mean-removed image."""
    data = np.asarray(image, dtype=np.float64)
    window = np.outer(np.hanning(data.shape[0]), np.hanning(data.shape[1]))
    spectrum = np.fft.fft2((data - data.mean()) * window)
    return np.abs(spectrum) ** 2 / np.sum(window**2)


def spectral_noise_sigma(image: np.ndarray, blur: Blur) -> float:
    """Estimate the additive white noise's standard deviation for a known blur.

    Two estimates, both of which can only read high (leaked signal or leftover texture adds
    power, never removes it), so the smaller is taken:

    * spectral: the mean power of the frequencies the blur erased (``|H| < 0.01``), when they
      cover at least 2% of the grid. Accurate for blurs that erase broad bands (Gaussian:
      within 1 to 4%); a motion blur erases only thin lines, and a sharp scene's signal leaks
      into them (Pleiades Neo read 3.6 for a true 2, Landsat 8 7.4);
    * :func:`patch_noise_sigma`, which needs no blur (Pleiades Neo 2.2; Landsat 8 11.5).

    A mild blur, such as a sensor's own MTF, erases nothing; only the patch estimate is used.
    """
    data = ensure_2d(np.asarray(image), "image")
    patch = patch_noise_sigma(data)
    noise_only = np.abs(blur.otf(data.shape)) < NOISE_ONLY
    if noise_only.mean() < MIN_NOISE_SHARE:
        return patch
    return min(float(np.sqrt(_windowed_power(data)[noise_only].mean())), patch)


def patch_noise_sigma(image: np.ndarray, patch: int = 7, keep: float = 0.3) -> float:
    """Estimate white noise from the least-textured patches (patch PCA; Liu et al., 2013).

    Image content occupies few directions of the ``patch x patch`` space of small patches,
    noise all of them equally, so the smallest eigenvalue of the patches' covariance is close
    to the noise variance. Three details keep it unbiased:

    * only the ``keep`` share of patches with the least texture is used, ranked on a copy
      smoothed by 5 px (ranking on the patches themselves, or on a lightly smoothed copy,
      favours patches where the noise happened to be small: pure noise of 3 read 2.0);
    * the eigenvalue is divided by the Marchenko-Pastur lower edge ``(1 - sqrt(p / n))^2``,
      where the smallest eigenvalue of ``n`` noise samples in ``p`` dimensions sits;
    * it needs no blur model.

    Pure noise is read within 2%; SPOT 6, Pleiades Neo and Sentinel-2 tiles (blurred) within
    3 to 20% high. A tile sharp up to Nyquist (Landsat 8) fills every direction and reads
    several times too high; erring high makes a Wiener filter smooth more, not amplify noise.
    """
    data = ensure_2d(np.asarray(image, dtype=np.float64), "image")
    patches = sliding_window_view(data, (patch, patch))[::2, ::2].reshape(-1, patch * patch)
    # Rank patches by the texture of a smoothed copy: ranking by their own variance would
    # favour patches where the noise happened to be small and bias the estimate low.
    smooth = gaussian_blur(data, SELECTION_SMOOTHING)
    texture = sliding_window_view(smooth, (patch, patch))[::2, ::2].reshape(-1, patch * patch)
    variance = texture.var(axis=1)
    patches = patches[variance <= np.quantile(variance, keep)]
    centred = patches - patches.mean(axis=0)
    smallest = np.linalg.eigvalsh(centred.T @ centred / len(centred))[0]
    # From n samples in p dimensions, the smallest eigenvalue of pure noise's covariance sits at
    # the Marchenko-Pastur lower edge sigma^2 (1 - sqrt(p / n))^2, not at sigma^2.
    edge = (1.0 - np.sqrt(patch * patch / len(centred))) ** 2
    return float(np.sqrt(max(smallest, 0.0) / edge))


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
