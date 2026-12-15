r"""The degradation model ``g = h * f + n``: blur kernels (PSFs), their OTFs, and noise.

An imaging system blurs the scene ``f`` with its point spread function ``h`` and adds noise
``n``:

.. math:: g(x, y) = (h * f)(x, y) + n(x, y) \quad\Longleftrightarrow\quad
          G(u, v) = H(u, v) F(u, v) + N(u, v).

``H``, the Fourier transform of the PSF, is the optical transfer function (OTF); its magnitude
is the modulation transfer function (MTF), the contrast kept at each spatial frequency.
Restoration (inverse, Wiener, constrained least squares) undoes ``H`` and must keep ``N`` from
being amplified where ``|H|`` is small.

PSFs (all odd-sized, centred, summing to 1):

* :func:`gaussian_psf` and :func:`gaussian_otf`: the usual model of a satellite sensor's blur.
  Sensors are characterised by their MTF at the Nyquist frequency; :func:`gaussian_sigma_for_mtf`
  turns that value into the Gaussian width (the formula of Wald's protocol). On the sensor's own
  grid the width is below a pixel, too narrow to sample, so the OTF is built in frequency.
* :func:`motion_psf`: a line of length ``L`` at angle ``theta`` (platform or camera motion).
* :func:`defocus_psf`: a uniform disk (out-of-focus optics); its OTF has rings of zeros.

Noise (each returns a new image): :func:`add_gaussian_noise` (sensor read noise),
:func:`add_poisson_noise` (photon counting), :func:`add_salt_pepper` (dead or saturated
detectors), :func:`add_stripes` (periodic interference, as removed by notch filters).
:func:`noise_sigma_for_bsnr` sets a Gaussian noise level from the blurred SNR used in
restoration studies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.core.validation import as_float_image
from ipstudio.frequency.fft_engine import radial_frequency
from ipstudio.spatial.convolution import convolve
from ipstudio.spatial.filters import gaussian_kernel

__all__ = [
    "Blur",
    "add_gaussian_noise",
    "add_poisson_noise",
    "add_salt_pepper",
    "add_stripes",
    "defocus_psf",
    "degrade",
    "gaussian_otf",
    "gaussian_psf",
    "gaussian_sigma_for_mtf",
    "motion_psf",
    "mtf_at",
    "noise_sigma_for_bsnr",
    "psf_to_otf",
]

#: Sub-pixel samples per pixel side used to draw motion lines and disks without jagged edges.
SUPERSAMPLE = 16

Rng = np.random.Generator | int | None


def gaussian_sigma_for_mtf(nyquist_gain: float, sampling_ratio: float = 1.0) -> float:
    r"""Width (pixels) of the Gaussian PSF whose MTF equals ``nyquist_gain`` at Nyquist.

    A Gaussian PSF of width ``sigma`` has the MTF ``exp(-2 pi^2 sigma^2 f^2)``. Setting it to
    ``G`` at the Nyquist frequency of a grid ``sampling_ratio`` times coarser than the image's,
    ``f = 1 / (2 r)`` cycles per pixel, gives

    .. math:: \sigma = r \, \frac{\sqrt{-2 \ln G}}{\pi}.

    ``sampling_ratio = 1`` describes the image's own sensor; the pan-sharpening ratio (4 for
    SPOT 6) gives the MS sensor's blur expressed on the PAN grid (Wald's protocol).
    """
    if not 0.0 < nyquist_gain < 1.0:
        raise ValueError(f"nyquist_gain must be in (0, 1); got {nyquist_gain}.")
    if sampling_ratio <= 0:
        raise ValueError(f"sampling_ratio must be positive; got {sampling_ratio}.")
    return float(sampling_ratio * np.sqrt(-2.0 * np.log(nyquist_gain)) / np.pi)


def gaussian_psf(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Return the sampled, normalized Gaussian PSF of width ``sigma`` pixels.

    Sampling a Gaussian narrower than about one pixel aliases: with ``sigma`` 0.62 (MTF 0.15
    at the image's own Nyquist) the sampled kernel keeps 0.30 there. Use :func:`gaussian_otf`
    to model a sensor on its own grid; sampled kernels are exact from ``sigma`` of about 1.
    """
    return gaussian_kernel(sigma, truncate)


def gaussian_otf(shape: tuple[int, int], sigma: float) -> np.ndarray:
    """Gaussian OTF ``exp(-2 pi^2 sigma^2 (fu^2 + fv^2))`` on the ``np.fft`` grid of ``shape``.

    Defined in frequency, it is exact at every frequency, including Nyquist, for any width;
    with ``sigma = gaussian_sigma_for_mtf(G)`` its value at ``(0.5, 0)`` is exactly ``G``.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative; got {sigma}.")
    fv = np.fft.fftfreq(shape[0])[:, None]
    fu = np.fft.fftfreq(shape[1])[None, :]
    return np.exp(-2.0 * np.pi**2 * sigma**2 * (fu * fu + fv * fv))


def _splat(points_y: np.ndarray, points_x: np.ndarray, radius: int) -> np.ndarray:
    """Accumulate equal-weight points (pixel units, centre 0) bilinearly on a grid."""
    size = 2 * radius + 1
    psf = np.zeros((size, size))
    y, x = points_y + radius, points_x + radius
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - y0, x - x0
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            np.add.at(psf, (y0 + dy, x0 + dx), wy * wx)
    return psf / psf.sum()


def motion_psf(length: float, angle: float = 0.0) -> np.ndarray:
    """Return the PSF of uniform linear motion over ``length`` pixels at ``angle`` degrees.

    ``angle`` is counter-clockwise from the image's x axis; rows grow downwards, so 90 degrees
    moves up the image. The line is sampled densely and spread bilinearly over the pixels it
    crosses, so any length and angle give a smooth kernel. ``length`` 0 is the identity.
    """
    if length < 0:
        raise ValueError(f"length must be non-negative; got {length}.")
    radius = int(np.ceil(length / 2)) + 1
    count = max(2, int(np.ceil(length * SUPERSAMPLE)) + 1)
    t = np.linspace(-length / 2, length / 2, count)
    theta = np.deg2rad(angle)
    return _splat(-t * np.sin(theta), t * np.cos(theta), radius)


def defocus_psf(radius: float) -> np.ndarray:
    """Return a uniform disk of ``radius`` pixels (out-of-focus blur).

    Edge pixels are weighted by the share of their area inside the disk.
    """
    if radius <= 0:
        raise ValueError(f"radius must be positive; got {radius}.")
    half = int(np.ceil(radius))
    offsets = (np.arange(SUPERSAMPLE) + 0.5) / SUPERSAMPLE - 0.5
    grid = np.arange(-half, half + 1)
    y = (grid[:, None] + offsets[None, :]).ravel()
    inside = (y[:, None] ** 2 + y[None, :] ** 2) <= radius * radius
    size = 2 * half + 1
    coverage = inside.reshape(size, SUPERSAMPLE, size, SUPERSAMPLE).mean(axis=(1, 3))
    return coverage / coverage.sum()


def psf_to_otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Return the OTF of ``psf`` on an image of ``shape`` (``np.fft`` layout, DC at ``[0, 0]``).

    The PSF is zero-padded and its centre moved to the origin before the transform.
    Multiplying an image's spectrum by it is circular convolution with the PSF.
    """
    psf = np.asarray(psf, dtype=np.float64)
    height, width = shape
    if psf.shape[0] > height or psf.shape[1] > width:
        raise ValueError(f"PSF {psf.shape} is larger than the image {shape}.")
    padded = np.zeros(shape)
    padded[: psf.shape[0], : psf.shape[1]] = psf
    padded = np.roll(padded, (-(psf.shape[0] // 2), -(psf.shape[1] // 2)), axis=(0, 1))
    return np.fft.fft2(padded)


@dataclass(frozen=True)
class Blur:
    """A blur that restoration filters can invert: a PSF, or a Gaussian defined in frequency.

    Give exactly one of ``psf`` (any kernel, sampled) or ``sigma`` (a Gaussian of that width in
    pixels, built as its exact OTF, the right model for a sensor on its own grid).
    """

    psf: np.ndarray | None = None
    sigma: float | None = None

    def __post_init__(self) -> None:
        if (self.psf is None) == (self.sigma is None):
            raise ValueError("Give exactly one of psf or sigma.")
        if self.sigma is not None and self.sigma <= 0:
            raise ValueError(f"sigma must be positive; got {self.sigma}.")

    @classmethod
    def from_mtf(cls, nyquist_gain: float, sampling_ratio: float = 1.0) -> Blur:
        """Gaussian blur of a sensor with MTF ``nyquist_gain`` at Nyquist.

        See :func:`gaussian_sigma_for_mtf` for ``sampling_ratio``.
        """
        return cls(sigma=gaussian_sigma_for_mtf(nyquist_gain, sampling_ratio))

    @property
    def reach(self) -> int:
        """How far (pixels) the blur spreads a point: the padding that avoids wrap-around."""
        if self.psf is not None:
            return int(max(self.psf.shape) // 2)
        return int(np.ceil(4.0 * self.sigma))

    def otf(self, shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        """OTF on the unshifted FFT grid of ``shape`` (the real-FFT half grid if ``half``)."""
        if self.sigma is not None:
            distance = radial_frequency(shape, half=half)
            return np.exp(-2.0 * np.pi**2 * self.sigma**2 * distance**2)
        full = psf_to_otf(self.psf, shape)
        if np.abs(full.imag).max() <= 1e-12 * np.abs(full).max():
            full = full.real  # a point-symmetric PSF has a real OTF
        return full[:, : shape[1] // 2 + 1] if half else full


def mtf_at(psf: np.ndarray, fu: float, fv: float = 0.0) -> float:
    """MTF ``|H|`` of a PSF at one frequency (cycles per pixel), from its exact DTFT."""
    psf = np.asarray(psf, dtype=np.float64)
    ry, rx = psf.shape[0] // 2, psf.shape[1] // 2
    y = np.arange(-ry, ry + 1)[:, None]
    x = np.arange(-rx, rx + 1)[None, :]
    return float(np.abs(np.sum(psf * np.exp(-2j * np.pi * (fu * x + fv * y)))))


def _rng(rng: Rng) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def noise_sigma_for_bsnr(blurred: np.ndarray, bsnr_db: float) -> float:
    """Return the Gaussian noise level giving a blurred-signal-to-noise ratio of ``bsnr_db``.

    ``BSNR = 10 log10(var(h * f) / sigma^2)``, with ``h * f`` the noiseless blurred image.
    """
    variance = float(np.var(np.asarray(blurred, dtype=np.float64)))
    return float(np.sqrt(variance / 10 ** (bsnr_db / 10)))


def add_gaussian_noise(image: np.ndarray, sigma: float, rng: Rng = None) -> np.ndarray:
    """Add zero-mean Gaussian noise of standard deviation ``sigma`` (image units)."""
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative; got {sigma}.")
    data = as_float_image(image)
    return data + _rng(rng).normal(0.0, sigma, data.shape)


def add_poisson_noise(
    image: np.ndarray, photons_at_peak: float, rng: Rng = None, peak: float | None = None
) -> np.ndarray:
    """Add photon (shot) noise.

    The image is read as expected photon counts, ``photons_at_peak`` at ``peak`` (default: the
    image maximum). Fewer photons, noisier image; the noise grows as the square root of the
    signal, unlike additive noise.
    """
    data = as_float_image(image)
    if np.any(data < 0):
        raise ValueError("Poisson noise needs a non-negative image.")
    if photons_at_peak <= 0:
        raise ValueError(f"photons_at_peak must be positive; got {photons_at_peak}.")
    peak = float(data.max()) if peak is None else float(peak)
    scale = photons_at_peak / (peak or 1.0)
    return _rng(rng).poisson(data * scale) / scale


def add_salt_pepper(
    image: np.ndarray,
    amount: float,
    rng: Rng = None,
    low: float | None = None,
    high: float | None = None,
) -> np.ndarray:
    """Set a share ``amount`` of the pixels to ``low`` or ``high``, half each.

    ``low`` and ``high`` default to the image's minimum and maximum.
    """
    if not 0.0 <= amount <= 1.0:
        raise ValueError(f"amount must be in [0, 1]; got {amount}.")
    data = as_float_image(image).copy()
    generator = _rng(rng)
    low = float(data.min()) if low is None else low
    high = float(data.max()) if high is None else high
    hit = generator.random(data.shape[:2]) < amount
    salt = generator.random(data.shape[:2]) < 0.5
    data[hit & salt] = high
    data[hit & ~salt] = low
    return data


def add_stripes(
    image: np.ndarray, amplitude: float, frequency: tuple[float, float], phase: float = 0.0
) -> np.ndarray:
    """Add the sinusoid ``amplitude cos(2 pi (fu x + fv y) + phase)``.

    ``frequency = (fu, fv)`` is in cycles per pixel: periodic interference, a pair of spikes
    in the spectrum.
    """
    data = as_float_image(image)
    fu, fv = frequency
    y = np.arange(data.shape[0])[:, None]
    x = np.arange(data.shape[1])[None, :]
    pattern = amplitude * np.cos(2 * np.pi * (fu * x + fv * y) + phase)
    return data + (pattern if data.ndim == 2 else pattern[:, :, None])


def degrade(
    image: np.ndarray,
    psf: np.ndarray | None = None,
    *,
    noise_sigma: float = 0.0,
    boundary: str = "wrap",
    rng: Rng = None,
) -> np.ndarray:
    """Apply the degradation model ``g = h * f + n`` with additive Gaussian noise.

    ``boundary="wrap"`` (circular convolution) is the model the frequency-domain restorations
    invert exactly; ``"symmetric"`` mirrors the image at its borders, closer to a real scene,
    which leaves small border errors after restoration.
    """
    blurred = as_float_image(image)
    if psf is not None:
        blurred = convolve(blurred, psf, mode=boundary)
    return add_gaussian_noise(blurred, noise_sigma, rng) if noise_sigma > 0 else blurred
