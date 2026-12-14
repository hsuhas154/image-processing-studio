"""Every way of fusing co-registered images, by name, for the app, the study and the notebook."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ipstudio.fusion.pca_fusion import fuse_average, fuse_pca
from ipstudio.fusion.wavelet_fusion import fuse_atrous, fuse_dwt

__all__ = ["BEST_WINDOW", "METHODS", "fuse", "is_wavelet", "rule_of"]

METHODS: tuple[str, ...] = (
    "average",
    "PCA weights",
    "DWT, largest",
    "DWT, energy",
    "a trous, largest",
    "a trous, energy",
)
#: Energy windows (pixels) with the highest PSNR on multi-focus pairs of all four sensors.
BEST_WINDOW = {"DWT": 3, "a trous": 5}


def is_wavelet(method: str) -> bool:
    """Whether the method works in a transform, and so has levels."""
    return method.startswith(("DWT", "a trous"))


def rule_of(method: str) -> str:
    """Return the selection rule of a wavelet method: ``"max"`` or ``"energy"``."""
    return "energy" if method.endswith("energy") else "max"


def fuse(
    images: Sequence[np.ndarray],
    method: str = "a trous, energy",
    *,
    levels: int = 4,
    window: int | None = None,
    wavelet: str = "db2",
) -> np.ndarray:
    """Fuse ``images`` with a method of :data:`METHODS`.

    ``levels``, ``window`` (default :data:`BEST_WINDOW`) and ``wavelet`` apply where the method
    has them.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}.")
    if method == "average":
        return fuse_average(images)
    if method == "PCA weights":
        return fuse_pca(images)
    transform = method.split(",")[0]
    settings = {
        "levels": levels,
        "rule": rule_of(method),
        "window": window or BEST_WINDOW[transform],
    }
    if transform == "DWT":
        return fuse_dwt(images, wavelet=wavelet, **settings)
    return fuse_atrous(images, **settings)
