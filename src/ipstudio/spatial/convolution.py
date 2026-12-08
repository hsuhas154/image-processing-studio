r"""Two-dimensional correlation and convolution, implemented from their definitions.

Correlation slides a kernel ``w`` over the image and sums the products,

.. math::

    (w \star f)(y, x) = \sum_{s=-a}^{a} \sum_{t=-b}^{b} w(s, t)\, f(y + s, x + t),

and convolution is correlation with the kernel rotated by 180 degrees,
``(w * f)(y, x) = \sum w(s, t) f(y - s, x - t)``. They coincide for symmetric kernels (box,
Gaussian, Laplacian); for an asymmetric one (a Sobel derivative) the sign of the result flips.

Three ways to compute the same thing:

* **direct**: one weighted, shifted copy of the padded image per kernel tap (``k_h k_w``
  passes over the image);
* **separable**: when the kernel is an outer product ``w = c r^T`` (rank 1: box, Gaussian), a
  1-D pass along the rows and one along the columns (``k_h + k_w`` passes). Rank is found from
  the singular values;
* **fft**: the convolution theorem, ``F\{w * f\} = W F``. The cost no longer grows with the
  kernel size; padding by the kernel radius makes the circular convolution of the FFT equal
  the linear one inside the image.

Before filtering, the image is padded by the kernel radius. ``"symmetric"`` (the default, also
used by the frequency module) mirrors including the edge pixel, ``d c b a | a b c d``;
``"reflect"`` mirrors without repeating it (OpenCV's default); ``"edge"`` repeats the edge
pixel; ``"wrap"`` treats the image as periodic (what an unpadded FFT does); ``"constant"`` pads
with zeros.

Every filter built on these functions has a reach equal to the kernel radius, which is its
block halo (:func:`kernel_operation`).
"""

from __future__ import annotations

import numpy as np
import scipy.fft

from ipstudio.core.blocks import BlockOperation, MemoryModel
from ipstudio.core.validation import as_float_image

__all__ = [
    "MODES",
    "convolve",
    "correlate",
    "kernel_operation",
    "pad_image",
    "separable_factors",
]

MODES = ("symmetric", "reflect", "edge", "wrap", "constant")
METHODS = ("auto", "direct", "separable", "fft")
#: "auto" chooses the FFT when the passes over the image exceed this multiple of log2(pixels).
#: Measured with scripts/benchmark_convolution.py: the FFT wins from 1.3 to 1.7 x log2(pixels)
#: at 1024 x 1024 and from 0.8 to 1.3 at 2048 x 2048.
FFT_PASSES_FACTOR = 1.3


def _check_kernel(kernel: np.ndarray) -> np.ndarray:
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 2:
        raise ValueError(f"The kernel must be 2-D; got shape {kernel.shape}.")
    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError(f"Kernel sides must be odd (a centre pixel); got {kernel.shape}.")
    return kernel


def separable_factors(
    kernel: np.ndarray, tol: float = 1e-10
) -> tuple[np.ndarray, np.ndarray] | None:
    """Column and row vectors with ``kernel = column x row``, or ``None`` if not rank 1.

    From the singular value decomposition: rank 1 when the second singular value is
    negligible next to the first.
    """
    kernel = _check_kernel(kernel)
    u, s, vt = np.linalg.svd(kernel)
    if s[0] == 0 or (s.size > 1 and s[1] > tol * s[0]):
        return None
    scale = np.sqrt(s[0])
    return u[:, 0] * scale, vt[0] * scale


def pad_image(band: np.ndarray, ry: int, rx: int, mode: str) -> np.ndarray:
    """Pad a 2-D band by ``ry`` rows and ``rx`` columns on each side (see :data:`MODES`)."""
    widths = ((ry, ry), (rx, rx))
    if mode == "constant":
        return np.pad(band, widths, mode="constant", constant_values=0.0)
    return np.pad(band, widths, mode=mode)


def _direct(band: np.ndarray, kernel: np.ndarray, mode: str) -> np.ndarray:
    """Sum of one weighted, shifted view of the padded band per kernel tap."""
    kh, kw = kernel.shape
    height, width = band.shape
    padded = pad_image(band, kh // 2, kw // 2, mode)
    out = np.zeros((height, width))
    for i in range(kh):
        for j in range(kw):
            weight = kernel[i, j]
            if weight != 0.0:
                out += weight * padded[i : i + height, j : j + width]
    return out


def _separable(band: np.ndarray, column: np.ndarray, row: np.ndarray, mode: str) -> np.ndarray:
    """Filter along the rows with ``row``, then along the columns with ``column``."""
    across = _direct(band, row[None, :], mode)
    return _direct(across, column[:, None], mode)


def _fft(band: np.ndarray, kernel: np.ndarray, mode: str) -> np.ndarray:
    """Correlation by the convolution theorem on the padded band, cropped back."""
    kh, kw = kernel.shape
    ry, rx = kh // 2, kw // 2
    height, width = band.shape
    padded = pad_image(band, ry, rx, mode)
    shape = tuple(scipy.fft.next_fast_len(n, real=True) for n in padded.shape)
    # Correlation is convolution with the rotated kernel; place its centre at the origin.
    rotated = kernel[::-1, ::-1]
    response = np.zeros(shape)
    rows = (np.arange(kh) - ry) % shape[0]
    cols = (np.arange(kw) - rx) % shape[1]
    response[np.ix_(rows, cols)] = rotated
    spectrum = scipy.fft.rfft2(padded, s=shape) * scipy.fft.rfft2(response)
    full = scipy.fft.irfft2(spectrum, s=shape)
    return full[ry : ry + height, rx : rx + width]


def _choose(kernel: np.ndarray, factors, pixels: int) -> str:
    passes = sum(kernel.shape) if factors is not None else int(np.count_nonzero(kernel))
    return (
        "fft"
        if passes > FFT_PASSES_FACTOR * np.log2(max(pixels, 2))
        else ("separable" if factors is not None else "direct")
    )


def correlate(
    image: np.ndarray,
    kernel: np.ndarray,
    *,
    mode: str = "symmetric",
    method: str = "auto",
) -> np.ndarray:
    """Correlate every band of ``image`` with ``kernel`` (float64 output, same shape).

    Parameters
    ----------
    image : np.ndarray
        ``(h, w)`` or ``(h, w, b)``.
    kernel : np.ndarray
        2-D weights with odd sides; the centre tap is the output pixel.
    mode : str
        Border handling, one of :data:`MODES`.
    method : {"auto", "direct", "separable", "fft"}
        ``"auto"`` uses the separable path for rank-1 kernels and switches to the FFT for
        large kernels. ``"separable"`` requires a rank-1 kernel.
    """
    kernel = _check_kernel(kernel)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode!r}.")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}.")
    data = as_float_image(image)
    factors = separable_factors(kernel) if method in ("auto", "separable") else None
    if method == "separable" and factors is None:
        raise ValueError("The kernel is not separable (rank > 1).")
    chosen = _choose(kernel, factors, data.shape[0] * data.shape[1]) if method == "auto" else method

    def one(band: np.ndarray) -> np.ndarray:
        if chosen == "separable":
            return _separable(band, *factors, mode)
        if chosen == "fft":
            return _fft(band, kernel, mode)
        return _direct(band, kernel, mode)

    if data.ndim == 2:
        return one(data)
    return np.stack([one(data[:, :, b]) for b in range(data.shape[2])], axis=2)


def convolve(
    image: np.ndarray,
    kernel: np.ndarray,
    *,
    mode: str = "symmetric",
    method: str = "auto",
) -> np.ndarray:
    """Convolve every band of ``image`` with ``kernel``: correlation with the kernel rotated."""
    return correlate(image, _check_kernel(kernel)[::-1, ::-1], mode=mode, method=method)


def kernel_operation(
    kernel: np.ndarray,
    *,
    mode: str = "symmetric",
    method: str = "auto",
    name: str = "correlation",
) -> BlockOperation:
    """Block operation correlating with ``kernel``; the halo is the kernel radius."""
    kernel = _check_kernel(kernel)
    radius = max(kernel.shape) // 2
    return BlockOperation(
        func=lambda block: correlate(block, kernel, mode=mode, method=method),
        halo=radius,
        name=name,
        # Per band: float output (8). Single band: float copy, padded copy and the running
        # sum or, for the FFT path, the padded band and two half spectra (about 48 bytes).
        memory=MemoryModel(per_band=8.0, work=48.0, extra=0.0, pad=radius, margin=1.25),
    )
