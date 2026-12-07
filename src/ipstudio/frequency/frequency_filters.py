r"""Frequency-domain filter design and application.

Filtering follows the convolution theorem, ``g = F^{-1}{ H(u, v) F(u, v) }``. Every transfer
function here is real and depends only on the distance ``D(u, v)`` from DC, measured in
**cycles per pixel** on the unshifted FFT grid (see :mod:`ipstudio.frequency.fft_engine`).
Real and radially symmetric means ``H(u, v) = H(-u, -v)``, so the filtered spectrum stays
Hermitian and the inverse transform is real up to round-off.

Low-pass transfer functions with cutoff ``D0``:

.. math::

    H_{ideal} = [D \le D_0], \quad
    H_{gauss} = e^{-D^2 / 2 D_0^2}, \quad
    H_{butter} = \frac{1}{1 + (D / D_0)^{2n}}

High-pass filters are ``1 - H_lp``. Band-reject filters with centre ``C`` and width ``W``
(Gonzalez and Woods, Digital Image Processing, 4th ed., table 4.7):

.. math::

    H_{ideal} = 0 \text{ for } |D - C| \le W/2, \quad
    H_{gauss} = 1 - e^{-\left(\frac{D^2 - C^2}{D W}\right)^2}, \quad
    H_{butter} = \frac{1}{1 + \left(\frac{D W}{D^2 - C^2}\right)^{2n}}

and band-pass filters are ``1 - H_br``.

Reach and block processing
--------------------------
A transfer function corresponds to a spatial kernel ``h = F^{-1}{H}``. The sharper the cutoff
in frequency, the longer the kernel rings in space. Gaussian kernels have no ringing and decay
fastest; Butterworth kernels ring more as the order grows (order 1 reaches about 25 pixels at
``D0 = 0.05``, order 4 about 60), approaching the ideal filter, whose kernel (a 2-D sinc)
decays so slowly that its absolute sum diverges: it is not local at all, which is also why it
produces visible ringing. :func:`filter_reach` measures how far a kernel reaches
(the half-width outside which only a ``tolerance`` fraction of ``sum |h|`` remains); filtering
pads by that reach to avoid circular wrap-around, and block processing uses it as the halo.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ipstudio.core.blocks import BlockOperation, MemoryModel
from ipstudio.core.validation import as_float_image, ensure_image
from ipstudio.frequency.fft_engine import (
    center,
    fast_shape,
    fft2,
    ifft2,
    pad_reflect,
    radial_frequency,
)

__all__ = [
    "MAX_RADIAL_FREQUENCY",
    "FilterFamily",
    "FilterKind",
    "FilterResult",
    "FilterSpec",
    "apply_transfer",
    "filter_operation",
    "filter_reach",
    "filter_with_intermediates",
    "frequency_memory_model",
    "impulse_response",
]

FilterFamily = Literal["ideal", "gaussian", "butterworth"]
FilterKind = Literal["lowpass", "highpass", "bandpass", "bandreject"]

#: Largest distance from DC on the grid: the corner, sqrt(0.5^2 + 0.5^2) cycles per pixel.
MAX_RADIAL_FREQUENCY = math.sqrt(0.5)

#: Transfer-function builder: maps an array shape to a real, unshifted transfer function.
Transfer = Callable[[tuple[int, int]], np.ndarray]


@dataclass(frozen=True)
class FilterSpec:
    """A radially symmetric frequency-domain filter.

    Attributes
    ----------
    kind : {"lowpass", "highpass", "bandpass", "bandreject"}
        Filter type.
    family : {"ideal", "gaussian", "butterworth"}
        Transfer-function shape.
    cutoff : float
        Cutoff ``D0`` (low/high-pass) or band centre ``C`` (band filters), in cycles per pixel.
    order : int
        Butterworth order ``n`` (steepness of the roll-off).
    width : float, optional
        Band width ``W`` in cycles per pixel (band filters only).
    """

    kind: FilterKind
    family: FilterFamily
    cutoff: float
    order: int = 2
    width: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("lowpass", "highpass", "bandpass", "bandreject"):
            raise ValueError(f"Unknown filter kind {self.kind!r}.")
        if self.family not in ("ideal", "gaussian", "butterworth"):
            raise ValueError(f"Unknown filter family {self.family!r}.")
        if not 0.0 < self.cutoff <= MAX_RADIAL_FREQUENCY:
            raise ValueError(
                f"cutoff must lie in (0, {MAX_RADIAL_FREQUENCY:.4f}] cycles per pixel; "
                f"got {self.cutoff}."
            )
        if isinstance(self.order, bool) or int(self.order) != self.order or self.order < 1:
            raise ValueError(f"order must be an integer >= 1; got {self.order}.")
        if self.is_band:
            if self.width is None or self.width <= 0:
                raise ValueError("Band filters need a positive width (cycles per pixel).")
        elif self.width is not None:
            raise ValueError("width applies to band-pass and band-reject filters only.")

    @property
    def is_band(self) -> bool:
        """True for band-pass and band-reject filters."""
        return self.kind in ("bandpass", "bandreject")

    @property
    def is_pass_type(self) -> bool:
        """True when the filter keeps the region around its cutoff or band (low/band-pass)."""
        return self.kind in ("lowpass", "bandpass")

    def response(self, d: np.ndarray) -> np.ndarray:
        """Evaluate ``H`` at distances ``d`` (cycles per pixel) from DC."""
        d = np.asarray(d, dtype=np.float64)
        base = self._band_reject(d) if self.is_band else self._low_pass(d)
        flip = self.kind in ("highpass", "bandpass")
        return 1.0 - base if flip else base

    def transfer(self, shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        """Transfer function on the unshifted FFT grid (``half``: real-FFT half grid)."""
        return self.response(radial_frequency(shape, half=half))

    def reach(self, tolerance: float = 1e-3) -> int:
        """Return the padding and halo width (kernel reach of the smooth part)."""
        return smooth_part_reach(self, tolerance=tolerance)[0]

    def index_units(self, shape: tuple[int, int]) -> tuple[float, float]:
        """Cutoff expressed in frequency-index units (``D0 = cutoff * size``) along each axis.

        This is the textbook ``D0`` for an image of this shape; it changes with image size,
        which is why the package stores cutoffs in cycles per pixel.
        """
        return (self.cutoff * shape[0], self.cutoff * shape[1])

    def _low_pass(self, d: np.ndarray) -> np.ndarray:
        d0 = self.cutoff
        if self.family == "ideal":
            return (d <= d0).astype(np.float64)
        if self.family == "gaussian":
            return np.exp(-(d**2) / (2.0 * d0**2))
        return 1.0 / (1.0 + (d / d0) ** (2 * int(self.order)))

    def _band_reject(self, d: np.ndarray) -> np.ndarray:
        c, w = self.cutoff, float(self.width)
        if self.family == "ideal":
            return (np.abs(d - c) > w / 2.0).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.family == "gaussian":
                ratio = (d**2 - c**2) / (d * w)  # -inf at DC: H = 1
                out = 1.0 - np.exp(-(ratio**2))
            else:
                ratio = (d * w) / (d**2 - c**2)  # +-inf on the band centre: H = 0
                out = 1.0 / (1.0 + ratio ** (2 * int(self.order)))
        return np.nan_to_num(out, nan=0.0)


@dataclass(frozen=True)
class FilterResult:
    """Intermediate stages of one filtering run (single band), all on the padded grid.

    ``spectrum`` and ``filtered_spectrum`` are unshifted complex arrays, ``transfer`` the real
    transfer function; use :func:`ipstudio.frequency.fft_engine.center` to display them.
    """

    spectrum: np.ndarray
    transfer: np.ndarray
    filtered_spectrum: np.ndarray
    output: np.ndarray
    pad: int


def apply_transfer(image: np.ndarray, transfer: Transfer, pad: int = 0) -> np.ndarray:
    """Filter every band of an image with a transfer-function builder.

    Implementation notes (all exact, they only save memory and time):

    * the real-input FFT (``rfft2``) is used: a real image's spectrum is Hermitian, so only
      ``N // 2 + 1`` columns are computed, stored and multiplied;
    * the transfer function is built once, on that half grid, and multiplied in place;
    * bands are filtered one at a time, so a multispectral image never holds more than one
      complex spectrum;
    * with padding, the padded size is extended to a fast FFT length (small prime factors only).
      Without padding the transform stays exactly circular.

    Parameters
    ----------
    image : np.ndarray
        ``(H, W)`` or ``(H, W, B)`` array in any units and numeric dtype.
    transfer : callable
        ``transfer(shape)`` returning the real, unshifted transfer function for that shape (for
        example ``FilterSpec(...).transfer``). Builders that accept ``half=True`` are asked for
        the real-FFT half grid directly; others are evaluated in full and sliced.
    pad : int
        Reflect padding on each side, normally the filter's reach (:func:`filter_reach`).

    Returns
    -------
    np.ndarray
        Filtered image as ``float64``, same shape and units as the input.
    """
    image = ensure_image(np.asarray(image), "image")
    height, width = image.shape[:2]
    padded_shape = (height + 2 * pad, width + 2 * pad)
    fft_shape = fast_shape(padded_shape) if pad else padded_shape
    extra = (fft_shape[0] - padded_shape[0], fft_shape[1] - padded_shape[1])
    h = _half_transfer(transfer, fft_shape)

    def filter_band(band: np.ndarray) -> np.ndarray:
        padded = pad_reflect(band.astype(np.float64, copy=False), pad, extra)
        spectrum = np.fft.rfft2(padded)
        del padded
        spectrum *= h
        result = np.fft.irfft2(spectrum, s=fft_shape)
        return result[pad : pad + height, pad : pad + width]

    if image.ndim == 2:
        return np.ascontiguousarray(filter_band(image))
    out = np.empty(image.shape, dtype=np.float64)
    for band in range(image.shape[2]):
        out[:, :, band] = filter_band(image[:, :, band])
    return out


def _half_transfer(transfer: Transfer, shape: tuple[int, int]) -> np.ndarray:
    """Transfer function on the real-FFT half grid ``(M, N // 2 + 1)``."""
    try:
        return transfer(shape, half=True)
    except TypeError:  # builder without a ``half`` option: evaluate in full and slice
        return transfer(shape)[:, : shape[1] // 2 + 1]


def filter_with_intermediates(image: np.ndarray, transfer: Transfer, pad: int = 0) -> FilterResult:
    """Filter a single-band image and keep the spectrum, transfer function and result."""
    image = as_float_image(image)
    if image.ndim != 2:
        raise ValueError("filter_with_intermediates expects a single-band (H, W) image.")
    padded = pad_reflect(image, pad)
    spectrum = fft2(padded)
    h = transfer(padded.shape)
    filtered = spectrum * h
    out = ifft2(filtered)
    if pad:
        out = out[pad : pad + image.shape[0], pad : pad + image.shape[1]]
    return FilterResult(
        spectrum=spectrum, transfer=h, filtered_spectrum=filtered, output=out, pad=pad
    )


def impulse_response(transfer: Transfer, size: int) -> np.ndarray:
    """Spatial kernel of a transfer function on a ``size x size`` grid, centred.

    ``h = center(F^{-1}{H})``: the filter's point-spread function, with the kernel origin at
    ``(size // 2, size // 2)``.
    """
    return center(ifft2(transfer((size, size))))


def filter_reach(
    transfer: Transfer,
    scale: float,
    *,
    tolerance: float = 1e-3,
    max_reach: int = 1024,
) -> tuple[int, bool]:
    """Half-width of the square window holding all but ``tolerance`` of ``sum |h|``.

    Parameters
    ----------
    transfer : callable
        Builder of the *smooth part* of the filter: the low-pass for a high-pass filter
        (``h_hp = delta - h_lp`` has the same tails), the band-pass for a band-reject filter.
    scale : float
        Characteristic frequency in cycles per pixel (cutoff or band width); the kernel's
        spatial extent is of order ``1 / scale`` and sets the evaluation grid.
    tolerance : float
        Fraction of the kernel's absolute mass allowed outside the window. It bounds the
        error of truncating the kernel relative to the image's value range.
    max_reach : int
        Upper limit returned for filters that are not effectively local.

    Returns
    -------
    reach : int
        Halo / padding width in pixels.
    converged : bool
        False when the tail did not fall below ``tolerance`` within the evaluation grid
        (ideal filters, very low Butterworth orders): the reach is then only an approximation.
    """
    size = int(min(4096, max(128, 2 ** math.ceil(math.log2(32.0 / scale)))))
    h = np.abs(impulse_response(transfer, size))
    c = size // 2
    offsets = np.abs(np.arange(size) - c)
    ring = np.maximum(offsets[:, None], offsets[None, :])  # Chebyshev distance: square halos
    mass = np.bincount(ring.ravel(), weights=h.ravel())
    tail = (mass.sum() - np.cumsum(mass)) / mass.sum()  # mass outside each half-width
    within = np.flatnonzero(tail <= tolerance)
    usable = size // 4  # beyond this, periodic wrap-around of the grid contaminates the tail
    if within.size == 0 or within[0] > usable:
        return min(max_reach, usable), False
    return min(max_reach, int(within[0])), bool(within[0] <= max_reach)


def frequency_memory_model(pad: int) -> MemoryModel:
    """Measured peak-memory model of :func:`apply_transfer` with padding ``pad``.

    Per band: the float64 output (8 bytes per pixel) and a float64 copy of the band being
    filtered (8). Working set on the padded grid: padded band, half spectrum and inverse
    transform (about 24 bytes per padded pixel). Measured with ``tracemalloc`` on 1, 3 and 6
    band images for every filter type; the 25% margin keeps the estimate above every
    measurement (``tests/frequency/test_memory_model.py``).
    """
    return MemoryModel(per_band=8.0, work=24.0, extra=8.0, pad=int(pad), margin=1.25)


def filter_operation(
    spec: FilterSpec, *, tolerance: float = 1e-3, max_reach: int = 1024
) -> BlockOperation:
    """Block operation applying ``spec`` with padding and halo equal to its reach."""
    reach = smooth_part_reach(spec, tolerance=tolerance, max_reach=max_reach)[0]
    return BlockOperation(
        func=lambda block: apply_transfer(block, spec.transfer, pad=reach),
        halo=reach,
        name=f"{spec.family}_{spec.kind}",
        memory=frequency_memory_model(reach),
    )


def smooth_part_reach(
    spec: FilterSpec, *, tolerance: float = 1e-3, max_reach: int = 1024
) -> tuple[int, bool]:
    """Reach of a filter from its smooth part (low-pass or band-pass equivalent)."""
    kind = "bandpass" if spec.is_band else "lowpass"
    smooth = FilterSpec(kind, spec.family, spec.cutoff, spec.order, spec.width)
    scale = min(spec.cutoff, spec.width) if spec.is_band else spec.cutoff
    return filter_reach(smooth.transfer, scale, tolerance=tolerance, max_reach=max_reach)
