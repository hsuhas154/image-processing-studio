r"""Fusing images in a wavelet transform, where each place can take its detail from one image.

Both images are split into an approximation (coarse brightness) and detail planes, one per
scale. At every position and scale the sharper image has the larger detail coefficients, so the
fused transform takes the details from whichever image is more *active* there, and the mean of
the approximations. Transforming back gives an image that is sharp wherever either was.

**Activity** (``rule``):

* ``"max"``: the coefficient's own magnitude. Simple, but noise decides where details are weak.
* ``"energy"``: the mean of the squared coefficients in a small window. Neighbours vote, so the
  choice is steadier; the window blurs the border between regions by about its own width.

With several bands the activities are summed first and all bands follow one choice, since
bands taken from different images would give false colours along edges.

**Transforms**:

* :func:`fuse_atrous`: the undecimated a trous transform. Every plane has the full resolution,
  so shifting the images shifts the result.
* :func:`fuse_dwt`: the decimated discrete wavelet transform (PyWavelets). Every level is half
  the size of the one before, which is compact, but keeping every second sample makes the
  coefficients depend on where the grid falls: shifting the images by one pixel changes the
  result, and switching between images leaves ringing near edges. :func:`shift_sensitivity`
  measures it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import pywt

from ipstudio.fusion.atrous import Decomposition, decompose
from ipstudio.fusion.pca_fusion import stack_sources
from ipstudio.spatial.filters import box_blur

__all__ = ["RULES", "fuse_atrous", "fuse_dwt", "selection_maps", "shift_sensitivity"]

Rule = Literal["max", "energy"]
RULES: tuple[str, ...] = ("max", "energy")


def _activity(detail: np.ndarray, rule: str, window: int) -> np.ndarray:
    """How much detail an image has at each position, all bands together."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}; got {rule!r}.")
    power = detail**2 if detail.ndim == 2 else (detail**2).sum(axis=2)
    return power if rule == "max" else box_blur(power, window)


def _choose(details: Sequence[np.ndarray], rule: str, window: int) -> np.ndarray:
    """Index of the most active image at each position (the first on a tie)."""
    return np.argmax([_activity(d, rule, window) for d in details], axis=0)


def _take(details: Sequence[np.ndarray], choice: np.ndarray) -> np.ndarray:
    result = details[0].copy()
    for k, detail in enumerate(details[1:], start=1):
        result[choice == k] = detail[choice == k]
    return result


def fuse_atrous(
    images: Sequence[np.ndarray], *, levels: int = 4, rule: Rule = "energy", window: int = 5
) -> np.ndarray:
    """Fuse with the a trous transform: active details, mean approximation."""
    parts = [decompose(s, levels) for s in stack_sources(images)]
    details = [
        _take(planes, _choose(planes, rule, window))
        for planes in zip(*(p.details for p in parts), strict=True)
    ]
    return Decomposition(details, np.mean([p.approximation for p in parts], axis=0)).reconstruct()


def selection_maps(
    images: Sequence[np.ndarray], *, levels: int = 4, rule: Rule = "energy", window: int = 5
) -> list[np.ndarray]:
    """Which image :func:`fuse_atrous` takes each detail from, finest plane first."""
    parts = [decompose(s, levels) for s in stack_sources(images)]
    return [
        _choose(planes, rule, window) for planes in zip(*(p.details for p in parts), strict=True)
    ]


def fuse_dwt(
    images: Sequence[np.ndarray],
    *,
    levels: int = 4,
    rule: Rule = "energy",
    window: int = 3,
    wavelet: str = "db2",
) -> np.ndarray:
    """Fuse with the decimated wavelet transform: active details, mean approximation.

    Horizontal, vertical and diagonal details are chosen separately. Samples are further apart
    at coarse levels, so ``window`` covers more ground there.
    """
    sources = stack_sources(images)
    deepest = pywt.dwt_max_level(min(sources[0].shape[:2]), pywt.Wavelet(wavelet).dec_len)
    if not 1 <= levels <= deepest:
        raise ValueError(f"levels must be between 1 and {deepest} for this image; got {levels}.")
    parts = [pywt.wavedec2(s, wavelet, level=levels, axes=(0, 1)) for s in sources]
    fused = [np.mean([p[0] for p in parts], axis=0)]
    for level in range(1, levels + 1):
        fused.append(
            tuple(
                _take(subbands, _choose(subbands, rule, window))
                for subbands in zip(*(p[level] for p in parts), strict=True)
            )
        )
    height, width = sources[0].shape[:2]  # odd sizes come back one sample larger
    return pywt.waverec2(fused, wavelet, axes=(0, 1))[:height, :width]


def shift_sensitivity(
    fuse: Callable[[Sequence[np.ndarray]], np.ndarray],
    images: Sequence[np.ndarray],
    *,
    shift: int = 1,
    margin: int = 64,
) -> float:
    """RMS change of the fused image when both inputs move by ``shift`` pixels diagonally.

    The inputs are cropped with and without the shift and the results compared where they show
    the same ground, ``margin`` pixels away from the borders. 0 means shift-invariant.
    """
    sources = stack_sources(images)
    if min(sources[0].shape[:2]) <= 2 * margin + 2 * shift:
        raise ValueError(f"The images are too small for a margin of {margin} px.")
    still = fuse([s[:-shift, :-shift] for s in sources])
    moved = fuse([s[shift:, shift:] for s in sources])
    a = still[shift:, shift:][margin:-margin, margin:-margin]
    b = moved[:-shift, :-shift][margin:-margin, margin:-margin]
    return float(np.sqrt(np.mean((a - b) ** 2)))
