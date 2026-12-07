r"""High-frequency emphasis, high-boost filtering and frequency-domain Laplacian sharpening.

High-frequency emphasis
-----------------------
.. math::

    H_{hfe}(u, v) = k_1 + k_2\, H_{hp}(u, v), \qquad k_1 \ge 0,\ k_2 \ge 0

``k1`` sets how much of the original (low-frequency) content is kept and ``k2`` how strongly the
high frequencies are amplified.

High-boost
----------
High-boost is the special case ``k1 = 1, k2 = A - 1`` with boost factor ``A >= 1``:

.. math::

    H_{hb} = 1 + (A - 1) H_{hp} \;\Longleftrightarrow\; g = f + (A - 1)\,(f - f_{lp})

i.e. unsharp masking with mask weight ``A - 1``: ``A = 1`` returns the image unchanged,
``A = 2`` is classic unsharp masking, ``A > 2`` boosts further. Because ``H_hp(0, 0) = 0`` the
DC gain is exactly 1, so mean brightness is preserved. (Some textbooks write high-boost as
``A f - f_lp``, whose DC gain is ``A - 1``: it brightens the image as well as sharpening it.)
This is the formulation of the original Fourier high-boost project,
``H = r + (1 - r) H_lp``, rewritten in terms of the high-pass filter.

Laplacian sharpening
--------------------
The Laplacian in the frequency domain is ``-4 pi^2 D^2`` (continuous form, ``D`` in cycles per
pixel) and sharpening is ``g = f - c * laplacian(f)``. The *discrete* 5-point Laplacian stencil
has the exact transfer function ``-(4 - 2 cos 2 pi fu - 2 cos 2 pi fv)``, which equals the
continuous form for small frequencies and makes frequency-domain sharpening identical to
spatial sharpening with the 3 x 3 kernel.

Colour images
-------------
Sharpening R, G and B independently amplifies chroma noise and causes colour fringes at
edges. The default ``representation="luminance"`` filters only the luma ``Y`` of BT.601 YCbCr
and leaves chroma untouched. Holding ``Cb`` and ``Cr`` fixed, the inverse transform adds the
same luma change to every channel, so this is computed as ``RGB + (Y' - Y)``.
``"per_band"`` filters every band (the only option for multispectral data).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ipstudio.core.blocks import BlockOperation
from ipstudio.core.validation import ensure_image
from ipstudio.frequency.fft_engine import frequency_grid
from ipstudio.frequency.frequency_filters import (
    FilterFamily,
    FilterSpec,
    Transfer,
    apply_transfer,
    filter_reach,
    frequency_memory_model,
    smooth_part_reach,
)
from ipstudio.io.color import LUMA_WEIGHTS

__all__ = [
    "EmphasisFilter",
    "LaplacianSharpening",
    "Representation",
    "enhance",
    "highboost",
    "laplacian_sharpening_transfer",
    "laplacian_transfer",
]

Representation = Literal["luminance", "per_band"]


@dataclass(frozen=True)
class EmphasisFilter:
    """High-frequency emphasis filter ``H = k1 + k2 * H_hp`` built on a high-pass filter.

    Attributes
    ----------
    family : {"ideal", "gaussian", "butterworth"}
        Family of the underlying high-pass filter.
    cutoff : float
        High-pass cutoff in cycles per pixel.
    k1, k2 : float
        Offset and high-frequency gain (both non-negative).
    order : int
        Butterworth order.
    """

    family: FilterFamily
    cutoff: float
    k1: float = 1.0
    k2: float = 1.0
    order: int = 2

    def __post_init__(self) -> None:
        if self.k1 < 0 or self.k2 < 0:
            raise ValueError(f"k1 and k2 must be non-negative; got {self.k1}, {self.k2}.")
        FilterSpec("highpass", self.family, self.cutoff, self.order)  # validates parameters

    @classmethod
    def highboost(
        cls, family: FilterFamily, cutoff: float, boost: float, order: int = 2
    ) -> EmphasisFilter:
        """High-boost filter ``H = 1 + (A - 1) H_hp`` with boost factor ``A >= 1``."""
        if boost < 1:
            raise ValueError(f"Boost factor A must be >= 1; got {boost}.")
        return cls(family=family, cutoff=cutoff, k1=1.0, k2=float(boost) - 1.0, order=order)

    @property
    def highpass(self) -> FilterSpec:
        """The underlying high-pass filter."""
        return FilterSpec("highpass", self.family, self.cutoff, self.order)

    @property
    def dc_gain(self) -> float:
        """Gain at zero frequency (``k1``, since the high-pass is 0 at DC)."""
        return self.k1

    def response(self, d: np.ndarray) -> np.ndarray:
        """Evaluate ``H`` at distances ``d`` (cycles per pixel) from DC."""
        return self.k1 + self.k2 * self.highpass.response(d)

    def transfer(self, shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        """Transfer function on the unshifted FFT grid (``half``: real-FFT grid)."""
        return self.k1 + self.k2 * self.highpass.transfer(shape, half=half)

    def reach(self, tolerance: float = 1e-3) -> int:
        """Return the padding and halo width: the reach of the high-pass part's kernel."""
        return smooth_part_reach(self.highpass, tolerance=tolerance)[0]

    def operation(
        self, representation: Representation = "per_band", tolerance: float = 1e-3
    ) -> BlockOperation:
        """Block operation for full-scene processing."""
        reach = self.reach(tolerance)
        return BlockOperation(
            func=lambda block: enhance(
                block, self.transfer, pad=reach, representation=representation
            ),
            halo=reach,
            name=f"hfe_{self.family}_k1{self.k1:g}_k2{self.k2:g}",
            memory=frequency_memory_model(reach),
        )


def enhance(
    image: np.ndarray,
    transfer: Transfer,
    *,
    pad: int = 0,
    representation: Representation = "luminance",
) -> np.ndarray:
    """Apply a transfer function to a grayscale, RGB or multispectral image.

    Parameters
    ----------
    image : np.ndarray
        ``(H, W)``, ``(H, W, 3)`` RGB or ``(H, W, B)`` array.
    transfer : callable
        ``transfer(shape)`` returning the unshifted transfer function.
    pad : int
        Reflect padding (normally the filter's reach).
    representation : {"luminance", "per_band"}
        For 3-band images, filter only luma (default) or every band. Other band counts are
        always filtered per band.

    Returns
    -------
    np.ndarray
        Filtered image in the input's units. Values may overshoot the input range (that is
        what sharpening does); clip only when storing to an integer format.
    """
    image = ensure_image(np.asarray(image), "image")
    if representation not in ("luminance", "per_band"):
        raise ValueError(
            f"representation must be 'luminance' or 'per_band'; got {representation!r}."
        )
    if image.ndim == 3 and image.shape[2] == 3 and representation == "luminance":
        # With chroma held fixed, converting back from YCbCr adds the same luma change to every
        # channel (R' = R + dY, G' = G + dY, B' = B + dY), so the full colour round trip is
        # unnecessary: filter Y, take the difference and add it to R, G and B.
        luma = np.zeros(image.shape[:2])
        for channel, weight in enumerate(LUMA_WEIGHTS):
            luma += weight * image[:, :, channel]
        delta = apply_transfer(luma, transfer, pad=pad)
        delta -= luma
        del luma
        out = np.empty(image.shape, dtype=np.float64)
        for channel in range(3):
            np.add(image[:, :, channel], delta, out=out[:, :, channel])
        return out
    return apply_transfer(image, transfer, pad=pad)


def highboost(
    image: np.ndarray,
    family: FilterFamily,
    cutoff: float,
    boost: float,
    *,
    order: int = 2,
    representation: Representation = "luminance",
    tolerance: float = 1e-3,
) -> np.ndarray:
    """High-boost filter an image: ``g = F^{-1}{(1 + (A - 1) H_hp) F}``, padded by its reach."""
    hb = EmphasisFilter.highboost(family, cutoff, boost, order)
    return enhance(image, hb.transfer, pad=hb.reach(tolerance), representation=representation)


def laplacian_transfer(
    shape: tuple[int, int], *, discrete: bool = True, half: bool = False
) -> np.ndarray:
    """Transfer function of the Laplacian operator.

    ``discrete=True`` gives the exact response of the 5-point stencil
    ``[[0, 1, 0], [1, -4, 1], [0, 1, 0]]``; ``discrete=False`` the continuous ``-4 pi^2 D^2``.
    """
    fu, fv = frequency_grid(shape, half=half)
    if discrete:
        return -(4.0 - 2.0 * np.cos(2 * np.pi * fu) - 2.0 * np.cos(2 * np.pi * fv))
    return -4.0 * np.pi**2 * (fu**2 + fv**2)


def laplacian_sharpening_transfer(
    shape: tuple[int, int], amount: float = 1.0, *, discrete: bool = True, half: bool = False
) -> np.ndarray:
    """``H = 1 - c * H_laplacian``: sharpening ``g = f - c * laplacian(f)``."""
    if amount < 0:
        raise ValueError(f"amount must be >= 0; got {amount}.")
    return 1.0 - amount * laplacian_transfer(shape, discrete=discrete, half=half)


@dataclass(frozen=True)
class LaplacianSharpening:
    """Frequency-domain Laplacian sharpening ``H = 1 - c * H_laplacian``.

    The discrete form is exactly the 3 x 3 stencil (reach 1 pixel). The continuous form
    ``1 + c 4 pi^2 D^2`` is the textbook expression; its spatial kernel decays slowly, so its
    reach is only approximate.
    """

    amount: float = 1.0
    discrete: bool = True

    def __post_init__(self) -> None:
        if self.amount < 0:
            raise ValueError(f"amount must be >= 0; got {self.amount}.")

    def transfer(self, shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        """Transfer function on the unshifted FFT grid (``half``: real-FFT grid)."""
        return laplacian_sharpening_transfer(shape, self.amount, discrete=self.discrete, half=half)

    def reach(self, tolerance: float = 1e-3) -> int:
        """Return the padding and halo width (1 for the discrete stencil)."""
        if self.discrete:
            return 1
        return filter_reach(
            lambda s: laplacian_transfer(s, discrete=False), 0.25, tolerance=tolerance
        )[0]
