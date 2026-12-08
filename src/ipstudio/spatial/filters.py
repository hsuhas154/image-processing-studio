r"""Spatial filters: smoothing, edge-preserving smoothing and sharpening, from their definitions.

**Smoothing (linear).** A box filter averages a ``k x k`` neighbourhood. A Gaussian weights
neighbours by distance,

.. math::

    w(s, t) \propto e^{-(s^2 + t^2) / 2\sigma^2},

sampled out to ``truncate * sigma`` pixels and normalized to sum 1 (so the mean brightness is
kept). Both kernels are separable; the Gaussian's spectrum is again a Gaussian, which is why
the spatial ``sigma`` and the frequency cutoff ``D0`` of the frequency module describe the same
filter when ``D0 = 1 / (2 pi sigma)`` cycles per pixel (:mod:`ipstudio.spatial.compare`).

**Median (non-linear).** Each pixel becomes the median of its neighbourhood: impulse ("salt and
pepper") noise disappears and step edges stay sharp, which no linear filter achieves.

**Bilateral (non-linear, edge-preserving).** A Gaussian whose weights also fall with the
difference in value,

.. math::

    g(p) = \frac{\sum_q w_s(\|p - q\|)\, w_r(|f(q) - f(p)|)\, f(q)}
                {\sum_q w_s(\|p - q\|)\, w_r(|f(q) - f(p)|)},

with ``w_s`` and ``w_r`` Gaussians of widths ``sigma_space`` (pixels) and ``sigma_range`` (image
units) over a circular window. Across an edge the value difference is large, so the other side
gets almost no weight: flat regions are smoothed, edges are not.

**Sharpening.** The Laplacian ``\nabla^2 f`` (5- or 9-point stencil) responds to rapid change;
``g = f - c \nabla^2 f`` sharpens. Unsharp masking adds back the detail a blur removes,
``g = f + k (f - G_\sigma * f)``; high-boost is the same with ``k = A - 1``, exactly the frequency
module's ``H = 1 + (A - 1) H_{hp}`` for a Gaussian high-pass.

Every filter has a reach (its kernel radius), which is its block halo; :class:`SpatialFilter`
bundles a filter's parameters, its reach and its block operation for the app and the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ipstudio.core.blocks import BlockOperation, MemoryModel
from ipstudio.core.validation import as_float_image
from ipstudio.spatial.convolution import correlate, pad_image

__all__ = [
    "SpatialFilter",
    "bilateral_filter",
    "box_blur",
    "box_kernel",
    "gaussian_blur",
    "gaussian_kernel",
    "gaussian_kernel1d",
    "gaussian_radius",
    "highboost",
    "laplacian",
    "laplacian_kernel",
    "laplacian_sharpen",
    "median_filter",
    "unsharp_mask",
]

DEFAULT_TRUNCATE = 4.0
#: Values per temporary window array of the median filter (bounds its memory).
_MEDIAN_CHUNK = 4_000_000


def box_kernel(size: int) -> np.ndarray:
    """``size x size`` averaging kernel (odd ``size``)."""
    if size < 1 or size % 2 == 0:
        raise ValueError(f"size must be a positive odd integer; got {size}.")
    return np.full((size, size), 1.0 / size**2)


def gaussian_radius(sigma: float, truncate: float = DEFAULT_TRUNCATE) -> int:
    """Kernel radius ``round(truncate * sigma)`` (as in SciPy)."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive; got {sigma}.")
    return int(truncate * sigma + 0.5)


def gaussian_kernel1d(sigma: float, truncate: float = DEFAULT_TRUNCATE) -> np.ndarray:
    """Return the sampled, normalized 1-D Gaussian of width ``sigma``, ``truncate * sigma`` long."""
    radius = gaussian_radius(sigma, truncate)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-(x**2) / (2.0 * sigma**2))
    return weights / weights.sum()


def gaussian_kernel(sigma: float, truncate: float = DEFAULT_TRUNCATE) -> np.ndarray:
    """2-D Gaussian kernel: the outer product of two 1-D ones (it is separable)."""
    g = gaussian_kernel1d(sigma, truncate)
    return np.outer(g, g)


def laplacian_kernel(neighbours: Literal[4, 8] = 4) -> np.ndarray:
    """Discrete Laplacian: the 5-point (4 neighbours) or 9-point (8 neighbours) stencil."""
    if neighbours == 4:
        return np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    if neighbours == 8:
        return np.array([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]])
    raise ValueError(f"neighbours must be 4 or 8; got {neighbours}.")


def box_blur(image: np.ndarray, size: int, *, mode: str = "symmetric") -> np.ndarray:
    """Mean of each ``size x size`` neighbourhood."""
    return correlate(image, box_kernel(size), mode=mode)


def gaussian_blur(
    image: np.ndarray,
    sigma: float,
    *,
    truncate: float = DEFAULT_TRUNCATE,
    mode: str = "symmetric",
) -> np.ndarray:
    """Gaussian smoothing (two 1-D passes; switches to the FFT for very wide kernels)."""
    return correlate(image, gaussian_kernel(sigma, truncate), mode=mode)


def _per_band(image: np.ndarray, func) -> np.ndarray:
    data = as_float_image(image)
    if data.ndim == 2:
        return func(data)
    return np.stack([func(data[:, :, b]) for b in range(data.shape[2])], axis=2)


def median_filter(image: np.ndarray, size: int = 3, *, mode: str = "symmetric") -> np.ndarray:
    """Median of each ``size x size`` neighbourhood (odd ``size``).

    The windows are strided views of the padded band; their medians are taken a strip of rows
    at a time, so the temporary copy stays below a few million values whatever the image size.
    """
    if size < 1 or size % 2 == 0:
        raise ValueError(f"size must be a positive odd integer; got {size}.")
    radius = size // 2

    def one(band: np.ndarray) -> np.ndarray:
        height, width = band.shape
        windows = sliding_window_view(pad_image(band, radius, radius, mode), (size, size))
        out = np.empty((height, width))
        rows = max(1, _MEDIAN_CHUNK // (width * size * size))
        for start in range(0, height, rows):
            strip = windows[start : start + rows].reshape(-1, width, size * size)
            out[start : start + rows] = np.median(strip, axis=-1)
        return out

    return _per_band(image, one)


def bilateral_filter(
    image: np.ndarray,
    sigma_space: float,
    sigma_range: float,
    *,
    radius: int | None = None,
    mode: str = "symmetric",
) -> np.ndarray:
    """Edge-preserving smoothing: Gaussian weights in space times Gaussian weights in value.

    Parameters
    ----------
    sigma_space : float
        Spatial width in pixels.
    sigma_range : float
        Value width in image units: differences well above it are not averaged across.
    radius : int, optional
        Window radius (circular window); by default ``round(2 * sigma_space)``.
    """
    if sigma_space <= 0 or sigma_range <= 0:
        raise ValueError("sigma_space and sigma_range must be positive.")
    radius = round(2.0 * sigma_space) if radius is None else int(radius)
    offsets = [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dy * dy + dx * dx <= radius * radius
    ]
    range_scale = -0.5 / sigma_range**2

    def one(band: np.ndarray) -> np.ndarray:
        height, width = band.shape
        padded = pad_image(band, radius, radius, mode)
        total = np.zeros((height, width))
        weights = np.zeros((height, width))
        for dy, dx in offsets:
            neighbour = padded[
                radius + dy : radius + dy + height, radius + dx : radius + dx + width
            ]
            spatial = np.exp(-(dy * dy + dx * dx) / (2.0 * sigma_space**2))
            weight = spatial * np.exp(range_scale * (neighbour - band) ** 2)
            total += weight * neighbour
            weights += weight
        return total / weights

    return _per_band(image, one)


def laplacian(
    image: np.ndarray, *, neighbours: Literal[4, 8] = 4, mode: str = "symmetric"
) -> np.ndarray:
    """Discrete Laplacian of every band."""
    return correlate(image, laplacian_kernel(neighbours), mode=mode, method="direct")


def laplacian_sharpen(
    image: np.ndarray,
    amount: float = 1.0,
    *,
    neighbours: Literal[4, 8] = 4,
    mode: str = "symmetric",
) -> np.ndarray:
    """``g = f - amount * laplacian(f)`` (the centre weight of the stencil is negative)."""
    if amount < 0:
        raise ValueError(f"amount must be >= 0; got {amount}.")
    data = as_float_image(image)
    return data - amount * laplacian(data, neighbours=neighbours, mode=mode)


def unsharp_mask(
    image: np.ndarray,
    sigma: float,
    amount: float = 1.0,
    *,
    truncate: float = DEFAULT_TRUNCATE,
    mode: str = "symmetric",
) -> np.ndarray:
    """``g = f + amount (f - G_sigma * f)``: add back the detail a Gaussian blur removes."""
    data = as_float_image(image)
    return data + amount * (data - gaussian_blur(data, sigma, truncate=truncate, mode=mode))


def highboost(
    image: np.ndarray,
    sigma: float,
    boost: float,
    *,
    truncate: float = DEFAULT_TRUNCATE,
    mode: str = "symmetric",
) -> np.ndarray:
    """High-boost ``g = f + (A - 1)(f - G_sigma * f)``; ``A = 1`` leaves the image unchanged.

    The same filter as the frequency module's ``1 + (A - 1) H_hp`` with a Gaussian high-pass of
    cutoff ``1 / (2 pi sigma)``; brightness is kept (the gain at DC is 1).
    """
    if boost < 1:
        raise ValueError(f"boost must be >= 1; got {boost}.")
    return unsharp_mask(image, sigma, boost - 1.0, truncate=truncate, mode=mode)


FilterKind = Literal["box", "gaussian", "median", "bilateral", "laplacian", "unsharp", "highboost"]


@dataclass(frozen=True)
class SpatialFilter:
    """A spatial filter with its parameters, reach and block operation.

    Attributes
    ----------
    kind : str
        ``"box"``, ``"gaussian"``, ``"median"``, ``"bilateral"``, ``"laplacian"`` (sharpening),
        ``"unsharp"`` or ``"highboost"``.
    size : int
        Window side for box and median.
    sigma : float
        Gaussian width in pixels (gaussian, unsharp, highboost) or spatial width (bilateral).
    sigma_range : float
        Bilateral value width, in image units.
    amount : float
        Sharpening strength (laplacian, unsharp) or boost ``A`` (highboost).
    neighbours : int
        Laplacian stencil (4 or 8).
    """

    kind: FilterKind
    size: int = 3
    sigma: float = 1.0
    sigma_range: float = 10.0
    amount: float = 1.0
    neighbours: int = 4

    def reach(self) -> int:
        """Halo in pixels: the radius of the filter's window."""
        if self.kind in ("box", "median"):
            return self.size // 2
        if self.kind == "laplacian":
            return 1
        if self.kind == "bilateral":
            return round(2.0 * self.sigma)
        return gaussian_radius(self.sigma)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Filter an image (every band)."""
        if self.kind == "box":
            return box_blur(image, self.size)
        if self.kind == "gaussian":
            return gaussian_blur(image, self.sigma)
        if self.kind == "median":
            return median_filter(image, self.size)
        if self.kind == "bilateral":
            return bilateral_filter(image, self.sigma, self.sigma_range)
        if self.kind == "laplacian":
            return laplacian_sharpen(image, self.amount, neighbours=self.neighbours)
        if self.kind == "unsharp":
            return unsharp_mask(image, self.sigma, self.amount)
        if self.kind == "highboost":
            return highboost(image, self.sigma, self.amount)
        raise ValueError(f"Unknown filter kind {self.kind!r}.")

    def operation(self) -> BlockOperation:
        """Block operation with halo equal to the reach."""
        reach = self.reach()
        return BlockOperation(
            func=self.apply,
            halo=reach,
            name=f"spatial_{self.kind}",
            # Per band: float output (8). Single band: float copy, padded copy, running sums
            # (two for the bilateral) and one shifted term (about 56 bytes), or the median's
            # bounded strip.
            memory=MemoryModel(per_band=8.0, work=56.0, extra=0.0, pad=reach, margin=1.25),
        )
