r"""Two-dimensional discrete Fourier transform: reference implementations and production path.

The 2-D DFT of an ``M x N`` image and its inverse are

.. math::

    F(u, v) = \sum_{x=0}^{M-1} \sum_{y=0}^{N-1} f(x, y)\, e^{-j 2\pi (ux/M + vy/N)},
    \qquad
    f(x, y) = \frac{1}{MN} \sum_{u=0}^{M-1} \sum_{v=0}^{N-1} F(u, v)\, e^{j 2\pi (ux/M + vy/N)}.

Three implementations are provided:

* :func:`dft2_naive`: the definition written as matrix products ``W_M f W_N`` with
  ``W_K[k, n] = exp(-j 2 pi k n / K)``. Cost ``O(MN(M + N))``; for teaching and tests.
* :func:`fft2_radix2`: recursive radix-2 Cooley-Tukey FFT applied separably along rows and
  columns, ``O(MN log(MN))``; power-of-two sizes only. Shows where the speed-up comes from.
* :func:`fft2` / :func:`ifft2`: the production path on NumPy's pocketfft (any size).

Frequency conventions
---------------------
Spectra are kept in **unshifted** order (DC at index ``[0, 0]``, as returned by the FFT) for all
computation. Frequencies are expressed in **cycles per pixel** (``numpy.fft.fftfreq`` order,
range ``[-0.5, 0.5)``), so a filter defined by a cutoff such as ``0.05`` cycles/pixel means the
same thing for a 512-pixel tile and a 40,000-pixel scene. Shifting DC to the centre
(:func:`center`) is done only for display. Building masks on the same unshifted grid as the
spectrum makes the half-pixel centring error of the earlier implementation impossible.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.fft

from ipstudio.core.validation import as_float_image, ensure_2d

__all__ = [
    "analysis_amplitude",
    "averaged_power_spectrum",
    "center",
    "combine_magnitude_phase",
    "dft2_naive",
    "dft_matrix",
    "fast_shape",
    "fft2",
    "fft2_radix2",
    "fft_radix2",
    "frequency_grid",
    "hann_window",
    "idft2_naive",
    "ifft2",
    "log_magnitude",
    "magnitude",
    "pad_reflect",
    "parabolic_offset",
    "phase",
    "power_spectrum",
    "radial_frequency",
    "uncenter",
    "windowed_amplitude",
]


# --------------------------------------------------------------------------- reference DFT


def dft_matrix(n: int, *, inverse: bool = False) -> np.ndarray:
    """Return the ``n x n`` DFT matrix ``W[k, m] = exp(-j 2 pi k m / n)`` (``+j`` if inverse)."""
    k = np.arange(n)
    sign = 1.0 if inverse else -1.0
    return np.exp(sign * 2j * np.pi * np.outer(k, k) / n)


def dft2_naive(image: np.ndarray) -> np.ndarray:
    """2-D DFT straight from the definition, as ``W_M f W_N``.

    Separability of the kernel ``exp(-j 2 pi (ux/M + vy/N))`` turns the double sum into a
    1-D DFT along columns (``W_M f``) followed by a 1-D DFT along rows (``... W_N``).
    """
    f = ensure_2d(np.asarray(image), "image")
    m, n = f.shape
    return dft_matrix(m) @ f @ dft_matrix(n)


def idft2_naive(spectrum: np.ndarray) -> np.ndarray:
    """Inverse of :func:`dft2_naive`: ``(1 / MN) conj(W_M) F conj(W_N)`` (complex result)."""
    spectrum = np.asarray(spectrum)
    m, n = spectrum.shape
    return dft_matrix(m, inverse=True) @ spectrum @ dft_matrix(n, inverse=True) / (m * n)


# --------------------------------------------------------------------------- radix-2 FFT


def fft_radix2(x: np.ndarray) -> np.ndarray:
    r"""Radix-2 decimation-in-time FFT along the last axis (length must be a power of two).

    The DFT of length ``N`` splits into the DFTs of the even- and odd-indexed samples:

    .. math::

        X[k] = E[k] + W_N^k O[k], \quad X[k + N/2] = E[k] - W_N^k O[k],
        \quad W_N = e^{-j 2\pi / N},

    applied recursively, giving ``log2 N`` levels of ``N`` operations each. Leading axes are
    processed in parallel (vectorized), so the function also transforms every row of an image.
    """
    x = np.asarray(x, dtype=np.complex128)
    n = x.shape[-1]
    if n == 0 or n & (n - 1):
        raise ValueError(f"fft_radix2 needs a power-of-two length; got {n}.")
    if n == 1:
        return x.copy()
    even = fft_radix2(x[..., 0::2])
    odd = fft_radix2(x[..., 1::2])
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + twiddle, even - twiddle], axis=-1)


def fft2_radix2(image: np.ndarray) -> np.ndarray:
    """2-D FFT by separability: radix-2 FFT of every row, then of every column."""
    f = ensure_2d(np.asarray(image), "image")
    rows = fft_radix2(f)
    return fft_radix2(rows.T).T


# --------------------------------------------------------------------------- production path


def fft2(image: np.ndarray) -> np.ndarray:
    """2-D FFT of a single-band image (unshifted, DC at ``[0, 0]``)."""
    return np.fft.fft2(ensure_2d(as_float_image(image), "image"))


def ifft2(spectrum: np.ndarray, *, real: bool = True) -> np.ndarray:
    """Inverse 2-D FFT. With ``real=True`` the (round-off level) imaginary part is dropped.

    Dropping it is only legitimate when the spectrum is Hermitian, which every filter in this
    package guarantees (``H(u, v) = H(-u, -v)`` on the unshifted grid); tests check that the
    discarded part is at round-off level.
    """
    result = np.fft.ifft2(np.asarray(spectrum))
    return result.real if real else result


def center(spectrum: np.ndarray) -> np.ndarray:
    """Move the DC term to the centre for display (``fftshift``)."""
    return np.fft.fftshift(spectrum, axes=(0, 1))


def uncenter(spectrum: np.ndarray) -> np.ndarray:
    """Inverse of :func:`center` (``ifftshift``)."""
    return np.fft.ifftshift(spectrum, axes=(0, 1))


def magnitude(spectrum: np.ndarray) -> np.ndarray:
    """Magnitude ``|F(u, v)|``."""
    return np.abs(spectrum)


def phase(spectrum: np.ndarray) -> np.ndarray:
    """Phase angle ``arg F(u, v)`` in radians, in ``(-pi, pi]``."""
    return np.angle(spectrum)


def power_spectrum(spectrum: np.ndarray) -> np.ndarray:
    """Power spectrum ``|F(u, v)|^2``."""
    return np.abs(spectrum) ** 2


def log_magnitude(spectrum: np.ndarray) -> np.ndarray:
    """``log(1 + |F|)``: compresses the dynamic range so that weak high frequencies are visible.

    The DC term of an image is typically ``10^4`` to ``10^6`` times larger than its
    high-frequency coefficients; a linear display would show a single bright dot.
    """
    return np.log1p(np.abs(spectrum))


def combine_magnitude_phase(magnitude_from: np.ndarray, phase_from: np.ndarray) -> np.ndarray:
    """Image whose spectrum has the magnitude of one image and the phase of another.

    The classic demonstration that phase carries the structure: the result looks like the
    image that supplied the *phase*, not the one that supplied the magnitude.
    """
    a = fft2(magnitude_from)
    b = fft2(phase_from)
    if a.shape != b.shape:
        raise ValueError(f"Images must have the same shape; got {a.shape} and {b.shape}.")
    return ifft2(np.abs(a) * np.exp(1j * np.angle(b)))


# --------------------------------------------------------------------------- frequency grids


def frequency_grid(shape: tuple[int, int], *, half: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Vertical and horizontal frequencies in cycles per pixel on the unshifted FFT grid.

    Parameters
    ----------
    shape : tuple of int
        ``(M, N)`` of the spatial array.
    half : bool
        Return the grid of the real-input FFT (``rfft2``): only the ``N // 2 + 1`` non-negative
        horizontal frequencies. A real image's spectrum is Hermitian, so the other half is
        redundant; working on half the grid halves memory and time.

    Returns
    -------
    fu, fv : np.ndarray
        Broadcastable arrays of shape ``(M, 1)`` and ``(1, N)`` (``(1, N // 2 + 1)`` if
        ``half``) with values in ``[-0.5, 0.5]``.
    """
    m, n = (int(s) for s in shape)
    fv = np.fft.rfftfreq(n) if half else np.fft.fftfreq(n)
    return np.fft.fftfreq(m)[:, None], fv[None, :]


def fast_shape(shape: tuple[int, int]) -> tuple[int, int]:
    """Smallest size at least ``shape`` whose FFT is fast (only small prime factors).

    An FFT of a length with a large prime factor is several times slower; a 5647-pixel axis
    padded by 33 on each side, for example, is better extended to 5760 = 2^7 x 3^2 x 5.
    """
    return tuple(int(scipy.fft.next_fast_len(int(s), real=True)) for s in shape)


def radial_frequency(shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
    """Distance from DC, ``D(u, v) = sqrt(fu^2 + fv^2)``, in cycles per pixel.

    Using cycles per pixel on both axes keeps the distance isotropic for non-square images,
    whereas a distance in frequency-index units (``sqrt(u^2 + v^2)``) stretches circles into
    ellipses whenever ``M != N``. ``D`` is symmetric, ``D(u, v) = D(-u, -v)``, by construction.
    """
    fu, fv = frequency_grid(shape, half=half)
    return np.hypot(fu, fv)


def pad_reflect(image: np.ndarray, pad: int, extra: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Reflect-pad ``pad`` pixels on each side of the two spatial axes.

    Multiplying spectra is *circular* convolution: without padding, a filter's response near
    one edge wraps around and mixes in pixels from the opposite edge. Padding by at least the
    filter's reach turns it into linear convolution over the original pixels; reflection (rather
    than zeros) avoids introducing an artificial dark frame whose edges would ring.

    ``extra`` adds further padding after the last row and column only (used to reach a fast FFT
    size); the original pixels then start at ``[pad, pad]``.
    """
    if pad < 0 or min(extra) < 0:
        raise ValueError(f"pad and extra must be >= 0; got {pad} and {extra}.")
    if pad == 0 and extra == (0, 0):
        return image
    widths = [(pad, pad + extra[0]), (pad, pad + extra[1])] + [(0, 0)] * (image.ndim - 2)
    return np.pad(image, widths, mode="symmetric")


def hann_window(shape: tuple[int, int]) -> np.ndarray:
    """Separable 2-D Hann window: tapers an image to zero at its borders.

    The FFT treats an image as periodic, so the jump between opposite borders acts like a
    strong edge and draws a bright cross through the spectrum. Tapering the borders first
    removes it, at the cost of slightly blurring spectral peaks.
    """
    return np.hanning(int(shape[0]))[:, None] * np.hanning(int(shape[1]))[None, :]


def windowed_amplitude(image: np.ndarray) -> np.ndarray:
    """Amplitude spectrum ``|F|`` of a mean-removed, Hann-windowed single-band image."""
    values = np.asarray(image, dtype=np.float64)
    return np.abs(np.fft.fft2((values - values.mean()) * hann_window(values.shape)))


def averaged_power_spectrum(
    image: np.ndarray,
    tile: int = 1024,
    *,
    max_tiles: int = 64,
    band: Callable[[np.ndarray], np.ndarray] | None = None,
    return_count: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Welch estimate of the power spectrum: the mean of Hann-windowed tile spectra.

    A full-resolution spectrum of a large image costs memory proportional to the image and
    resolves frequencies far more finely than a screen can show. Averaging the power spectra
    of tiles gives a ``tile x tile`` estimate whose noise falls as more tiles are averaged,
    which also makes periodic-noise spikes stand out more clearly. Tiles overlap by half and
    are spread evenly over the image when there are more than ``max_tiles`` candidates.

    Parameters
    ----------
    image : np.ndarray
        ``(H, W)`` or ``(H, W, B)`` array (any numeric dtype, read tile by tile).
    tile : int
        Tile side; images smaller than this use one tile of their own (square) size.
    max_tiles : int
        Upper bound on the number of tiles averaged.
    band : callable, optional
        Maps a tile ``(h, w[, B])`` to the 2-D array to analyse (for example luma). Required
        for multi-band input.
    return_count : bool
        Also return the number of tiles averaged.

    Returns
    -------
    np.ndarray or (np.ndarray, int)
        Unshifted mean power spectrum of shape ``(tile, tile)`` (and the tile count).
    """
    height, width = image.shape[:2]
    if image.ndim == 3 and band is None:
        raise ValueError("Multi-band input needs a band function (for example luma).")
    size = int(min(tile, height, width))
    step = max(1, size // 2)
    rows = list(range(0, height - size + 1, step))
    cols = list(range(0, width - size + 1, step))
    positions = [(r, c) for r in rows for c in cols]
    if len(positions) > max_tiles:
        picks = np.linspace(0, len(positions) - 1, max_tiles).round().astype(int)
        positions = [positions[i] for i in picks]
    window = hann_window((size, size))
    total = np.zeros((size, size))
    for r, c in positions:
        piece = image[r : r + size, c : c + size]
        values = np.asarray(band(piece) if band is not None else piece, dtype=np.float64)
        values = (values - values.mean()) * window
        total += np.abs(np.fft.fft2(values)) ** 2
    mean = total / len(positions)
    return (mean, len(positions)) if return_count else mean


def analysis_amplitude(
    image: np.ndarray,
    *,
    tile: int = 1024,
    band: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, str]:
    """Amplitude spectrum used for analysis and display, and how it was computed.

    One rule for every spectrum the package shows or analyses (the periodic-noise detector and
    the app's panels alike): images larger than ``tile`` along either axis use the square root
    of the averaged power spectrum of Hann-windowed tiles (:func:`averaged_power_spectrum`,
    Welch); smaller ones a single Hann-windowed FFT of the whole image. Both remove the mean
    first, so the two cases are comparable.

    Parameters
    ----------
    image : np.ndarray
        Single-band image, or multi-band with ``band``.
    tile : int
        Tile side for the averaged spectrum (also the size above which it is used).
    band : callable, optional
        Maps an ``(h, w, B)`` array to the 2-D array to analyse (for example luma).

    Returns
    -------
    amplitude : np.ndarray
        Unshifted amplitude spectrum (``tile x tile`` or smaller when averaged).
    description : str
        Short description of the computation, for captions.
    """
    image = np.asarray(image)
    if image.ndim == 3 and band is None:
        raise ValueError("Multi-band input needs a band function (for example luma).")
    if max(image.shape[:2]) > tile:
        power, count = averaged_power_spectrum(image, tile, band=band, return_count=True)
        size = power.shape[0]
        return np.sqrt(power), f"averaged over {count} tiles of {size} px (Hann-windowed, Welch)"
    data = ensure_2d(as_float_image(band(image) if band is not None else image), "image")
    return windowed_amplitude(data), "exact, from one FFT of the whole image (Hann-windowed)"


def parabolic_offset(left: float, centre: float, right: float) -> float:
    """Vertex offset in ``[-0.5, 0.5]`` of the parabola through three equally spaced samples.

    Locates a peak between grid points: for samples ``y(-1), y(0), y(1)`` around a maximum the
    vertex lies at ``0.5 (y(-1) - y(1)) / (y(-1) - 2 y(0) + y(1))``. Used to refine
    correlation peaks and spectral peaks to a fraction of a sample.
    """
    denominator = left - 2.0 * centre + right
    if denominator >= 0:  # not a strict maximum; keep the integer position
        return 0.0
    return float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
