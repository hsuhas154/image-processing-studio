r"""Image borders in frequency-domain restoration.

Filters applied with the FFT treat the image as periodic. A real image is not, and near its
borders a restoration filter, whose equivalent kernel reaches far beyond the blur, mixes the
two sides of the image. Two remedies, chosen by the blur's symmetry:

* **mirror padding** (by ``max(32, 4 x reach)`` pixels) for a blur that looks the same mirrored
  (a Gaussian, a defocus disk): the mirrored margin is exactly what the blur would have
  produced there, and the restoration is clean up to the border;
* **periodic-plus-smooth decomposition** (Moisan, 2011) for a directional blur. Mirroring flips
  it (a motion at 30 degrees becomes 150 degrees beyond a vertical border), so a mirrored margin
  no longer matches the blur being undone. Instead the image is split exactly into
  ``u = p + s``: ``s`` is the smooth image, solution of Laplace's equation, that carries the
  jumps between opposite borders (and any ramp across the image), and ``p`` is periodic. ``p``
  is restored circularly, with no border artefact whatever the blur's direction; ``s`` is so
  smooth that the blur leaves it almost unchanged, and is added back as it is.

Measured on Wiener restorations at a BSNR of 30 dB (PSNR in dB):

==========================  ========  ======  ====================  =====================
scene, blur                 degraded  mirror  periodic plus smooth  edge taper (rejected)
==========================  ========  ======  ====================  =====================
SPOT 6 crop, motion 30 deg  28.3      31.3    35.2                  34.9
SPOT 6 crop, defocus r 3    30.2      35.5    35.4                  35.2
ramp scene, motion 30 deg   40.5      41.9    41.5                  30.6
ramp scene, defocus r 3     40.8      44.3    43.4                  31.0
==========================  ========  ======  ====================  =====================

Edge tapering (as MATLAB's ``edgetaper``: blending the border into the circularly blurred
image) was rejected: on a scene with a brightness ramp the circular blur mixes in the opposite
border, and the blend is far from the truth.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ipstudio.restoration.degradation import Blur

__all__ = ["is_mirror_symmetric", "periodic_smooth", "restore_with_borders"]

#: Smallest mirror padding used for restoration (pixels).
MIN_PAD = 32


def is_mirror_symmetric(blur: Blur) -> bool:
    """Tell whether the PSF equals its left-right and up-down mirror images (Gaussian, disk)."""
    if blur.psf is None:
        return True  # an isotropic Gaussian
    psf = np.asarray(blur.psf)
    scale = np.abs(psf).max() or 1.0
    return bool(
        np.abs(psf - psf[::-1, :]).max() <= 1e-9 * scale
        and np.abs(psf - psf[:, ::-1]).max() <= 1e-9 * scale
    )


def periodic_smooth(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a single-band image into its periodic and smooth components, ``u = p + s``.

    ``s`` solves the discrete Poisson equation whose source is the jump between opposite
    borders, computed in one FFT (Moisan, 2011). For an image that is already periodic, ``s``
    is zero.
    """
    u = np.asarray(image, dtype=np.float64)
    rows, cols = u.shape
    jumps = np.zeros_like(u)
    jumps[0, :] = u[-1, :] - u[0, :]
    jumps[-1, :] = -jumps[0, :]
    jumps[:, 0] += u[:, -1] - u[:, 0]
    jumps[:, -1] -= u[:, -1] - u[:, 0]
    q = np.arange(rows)[:, None]
    r = np.arange(cols)[None, :]
    denominator = 2.0 * np.cos(2 * np.pi * q / rows) + 2.0 * np.cos(2 * np.pi * r / cols) - 4.0
    denominator[0, 0] = 1.0
    spectrum = np.fft.fft2(jumps) / denominator
    spectrum[0, 0] = 0.0
    smooth = np.real(np.fft.ifft2(spectrum))
    return u - smooth, smooth


def restore_with_borders(
    image: np.ndarray, blur: Blur, restore: Callable[[np.ndarray, int], np.ndarray]
) -> np.ndarray:
    """Run ``restore(image, pad)`` with the border treatment the blur needs (bands one by one).

    ``restore`` applies a frequency-domain filter with the given mirror padding.
    """
    data = np.asarray(image, dtype=np.float64)
    if is_mirror_symmetric(blur):
        return restore(data, max(MIN_PAD, 4 * blur.reach))

    def one(band: np.ndarray) -> np.ndarray:
        periodic, smooth = periodic_smooth(band)
        return restore(periodic, 0) + smooth

    if data.ndim == 2:
        return one(data)
    return np.stack([one(data[:, :, k]) for k in range(data.shape[2])], axis=2)
