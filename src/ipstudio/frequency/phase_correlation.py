r"""Translation estimation by phase correlation, and sub-pixel Fourier shifts.

Fourier shift theorem: translating an image by ``s = (sy, sx)`` multiplies its spectrum by a
phase ramp, ``f(x - s) <-> F(u) e^{-j 2 pi (u . s)}``. The normalized cross-power spectrum of a
moved image and its reference therefore keeps only that ramp,

.. math::

    R(u, v) = \frac{F_m\, \overline{F_r}}{|F_m\, \overline{F_r}|}
            = e^{-j 2\pi (u s_y + v s_x)},

whose inverse transform is an impulse at ``s``. Normalizing away the magnitudes makes the peak
sharp and insensitive to brightness and contrast differences, which is why phase correlation
works between a PAN band and an MS intensity image. A parabola through the peak and its two
neighbours on each axis refines the position to a fraction of a pixel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.core.validation import as_float_image, ensure_2d, ensure_same_shape
from ipstudio.frequency.fft_engine import fft2, frequency_grid, ifft2

__all__ = ["ShiftEstimate", "fourier_shift", "phase_correlation"]


@dataclass(frozen=True)
class ShiftEstimate:
    """Estimated translation ``(dy, dx)`` in pixels and the correlation peak height (0 to 1)."""

    dy: float
    dx: float
    peak: float

    @property
    def magnitude(self) -> float:
        """Length of the shift vector in pixels."""
        return float(np.hypot(self.dy, self.dx))


def phase_correlation(
    reference: np.ndarray, moving: np.ndarray, *, window: bool = True
) -> ShiftEstimate:
    """Estimate the translation that maps ``reference`` onto ``moving``.

    ``moving(y, x) ~= reference(y - dy, x - dx)``: shift the reference by ``(dy, dx)`` to align
    it with ``moving`` (positive ``dy`` is down, positive ``dx`` is right).

    Parameters
    ----------
    reference, moving : np.ndarray
        Single-band images of equal shape.
    window : bool
        Apply a Hann window first, suppressing the spurious zero-shift peak produced by the
        image borders (recommended for real images; disable for exactly periodic test data).

    Returns
    -------
    ShiftEstimate
        Shift with sub-pixel refinement; ``peak`` near 1 means a clean, reliable match.
    """
    reference = ensure_2d(as_float_image(reference), "reference")
    moving = ensure_2d(as_float_image(moving), "moving")
    ensure_same_shape(reference, moving, ("reference", "moving"))
    m, n = reference.shape
    if window:
        w = np.hanning(m)[:, None] * np.hanning(n)[None, :]
        reference = (reference - reference.mean()) * w
        moving = (moving - moving.mean()) * w

    cross = fft2(moving) * np.conj(fft2(reference))
    surface = ifft2(cross / np.maximum(np.abs(cross), 1e-15))
    row, col = np.unravel_index(int(np.argmax(surface)), surface.shape)

    dy = row + _parabolic_offset(
        surface[(row - 1) % m, col], surface[row, col], surface[(row + 1) % m, col]
    )
    dx = col + _parabolic_offset(
        surface[row, (col - 1) % n], surface[row, col], surface[row, (col + 1) % n]
    )
    # Indices past the midpoint are negative shifts (the correlation surface is periodic).
    dy = dy - m if dy > m / 2 else dy
    dx = dx - n if dx > n / 2 else dx
    return ShiftEstimate(dy=float(dy), dx=float(dx), peak=float(surface[row, col]))


def fourier_shift(image: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Translate an image by a (sub-pixel) amount through a spectral phase ramp.

    The shift is circular: content leaving one edge re-enters at the opposite edge.
    """
    image = ensure_2d(as_float_image(image), "image")
    fu, fv = frequency_grid(image.shape)
    ramp = np.exp(-2j * np.pi * (fu * dy + fv * dx))
    return ifft2(fft2(image) * ramp)


def _parabolic_offset(left: float, centre: float, right: float) -> float:
    """Vertex offset in (-0.5, 0.5) of the parabola through three equally spaced samples."""
    denominator = left - 2.0 * centre + right
    if denominator >= 0:  # not a strict maximum; keep the integer position
        return 0.0
    return float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
