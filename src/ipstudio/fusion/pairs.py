"""Image pairs to fuse, made from one sharp scene so that the right answer is known.

A camera with a shallow depth of field keeps only part of a scene in focus. Two exposures focused
on different parts hold everything sharp between them. :func:`multifocus_pair` imitates that
on a satellite tile: the scene is blurred, and each image shows the sharp scene in its own
region and the blurred one in the other. The scene itself is the perfect fusion result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ipstudio.core.validation import as_float_image
from ipstudio.spatial.filters import gaussian_blur

__all__ = ["LAYOUTS", "MultifocusPair", "multifocus_pair", "region_mask"]

Layout = Literal["halves", "patches"]
LAYOUTS: tuple[str, ...] = ("halves", "patches")


@dataclass(frozen=True)
class MultifocusPair:
    """Two complementary images, the scene they come from and where the first is sharp (1)."""

    first: np.ndarray
    second: np.ndarray
    truth: np.ndarray
    mask: np.ndarray

    @property
    def images(self) -> list[np.ndarray]:
        """Both images, as the fusion functions take them."""
        return [self.first, self.second]


def region_mask(
    shape: tuple[int, int], layout: Layout = "patches", *, feather: float = 2.0, seed: int = 0
) -> np.ndarray:
    """Where the first image is sharp: 1 inside, 0 outside, a ramp of ``feather`` px between.

    ``"halves"`` splits the image down the middle. ``"patches"`` scatters irregular regions
    covering half of it, with much more border, which is where fusion is hard.
    """
    height, width = shape
    if layout == "halves":
        mask = np.zeros(shape)
        mask[:, : width // 2] = 1.0
    elif layout == "patches":
        noise = np.random.default_rng(seed).normal(size=shape)
        field = gaussian_blur(noise, min(height, width) / 16.0)
        mask = (field > np.median(field)).astype(np.float64)
    else:
        raise ValueError(f"layout must be one of {LAYOUTS}; got {layout!r}.")
    return gaussian_blur(mask, feather) if feather > 0 else mask


def multifocus_pair(
    scene: np.ndarray,
    *,
    blur: float = 2.0,
    layout: Layout = "patches",
    feather: float = 2.0,
    noise: float = 0.0,
    seed: int = 0,
) -> MultifocusPair:
    """Two images of ``scene``, each sharp where the other is blurred (Gaussian ``blur`` px).

    ``noise`` adds independent Gaussian noise of that standard deviation to each image. ``truth``
    stays clean.
    """
    truth = as_float_image(scene)
    if noise < 0:
        raise ValueError(f"noise must not be negative; got {noise}.")
    soft = gaussian_blur(truth, blur)
    mask = region_mask(truth.shape[:2], layout, feather=feather, seed=seed)
    m = mask if truth.ndim == 2 else mask[:, :, None]
    first, second = m * truth + (1 - m) * soft, (1 - m) * truth + m * soft
    if noise > 0:
        rng = np.random.default_rng(seed + 1)
        first = first + rng.normal(0.0, noise, truth.shape)
        second = second + rng.normal(0.0, noise, truth.shape)
    return MultifocusPair(first, second, truth, mask)
