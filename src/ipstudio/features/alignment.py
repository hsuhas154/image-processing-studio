r"""Alignment of multispectral bands with the PAN: measured, and corrected when needed.

Pan-sharpening adds PAN detail to every band, so a band that sits a fraction of a pixel off gets
its detail in the wrong place. The difficulty is that bands *look* different: vegetation is dark
in red and bright in near infrared. Comparing a band with the PAN directly mistakes such
differences for shifts of up to 0.3 pixels on real scenes, and phase correlation, where every
frequency counts equally, does no better.

**A reference that looks alike.** Each band is therefore compared with a prediction of itself: the
weighted sum of the PAN (degraded to the MS grid) and all *other* bands that comes closest to it.
The prediction has the band's content at the other images' position.

**Measuring.** If the band ``m`` shows the reference's content ``p`` displaced by ``d``, then near
the right answer

.. math:: p(x) \approx b + a\, m(x + d) \approx b + a\, m(x) + a\, d \cdot \nabla m(x),

a linear regression of the reference on the band and its two derivatives, whose coefficients give
``d``. Repeating it on the band shifted back by the current estimate converges to the shift with
the highest correlation. The image is cut into tiles, each gives its own estimate, and the median
counts. Their scatter gives the uncertainty, so a shift is corrected only when it is both large
enough to matter and certain to be there.

**One band at a time.** A displaced band also spoils the predictions of the others, which then seem
to move the other way. So only the worst band is corrected, then all are measured again
(:func:`find_shifts`). A shift common to all bands is looked for last, by comparing the PAN with
its own prediction from them.

**Correcting.** :func:`shift_image` resamples once with a windowed sinc, which keeps detail up to
almost the finest period (cubic interpolation would soften the band). It is a local filter: a
window of a scene gets the same result as the whole scene.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import correlate1d

from ipstudio.core.validation import as_float_image, ensure_2d, ensure_same_shape

__all__ = [
    "REACH",
    "Alignment",
    "BandShift",
    "align_bands",
    "estimate_shift",
    "find_shifts",
    "measure_band_shifts",
    "measure_common_shift",
    "reach_of",
    "shift_image",
]

#: Pixels of the image on each side that a shifted pixel depends on (for shifts below 1 px).
REACH = 9
_BETA = 6.0  # Kaiser window: ripple below 0.2% over the lower 85% of the frequencies
#: Tiles whose band follows its reference less than this say nothing about the shift.
MIN_CORRELATION = 0.5
MAX_SHIFT = 3.0
#: Side of the tiles that each give their own estimate.
TILE = 128


def _sinc_kernel(shift: float) -> np.ndarray:
    """Taps at ``-REACH..REACH`` that move content by ``shift`` pixels (at most 1 in size)."""
    at = np.arange(-REACH, REACH + 1) + shift
    inside = np.clip(1.0 - (at / REACH) ** 2, 0.0, None)
    taps = np.sinc(at) * np.i0(_BETA * np.sqrt(inside)) * (np.abs(at) < REACH)
    return taps / taps.sum()


def reach_of(shifts: Sequence[tuple[float, float]]) -> int:
    """Pixels on each side that bands shifted by ``shifts`` depend on."""
    largest = max((abs(float(v)) for pair in shifts for v in pair), default=0.0)
    return REACH * int(np.ceil(largest))


def shift_image(image: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Move content down by ``dy`` and right by ``dx`` pixels, with mirrored borders."""
    out = ensure_2d(as_float_image(image), "image")
    for axis, shift in enumerate((dy, dx)):
        if not abs(shift) <= MAX_SHIFT + 1:
            raise ValueError(f"Shifts of up to {MAX_SHIFT + 1:g} px are supported; got {shift}.")
        steps = int(np.ceil(abs(shift))) if shift else 0
        for _ in range(steps):  # more than one pixel: several passes of at most one
            out = correlate1d(out, _sinc_kernel(shift / steps), axis=axis, mode="reflect")
    return out


def estimate_shift(
    reference: np.ndarray, moving: np.ndarray, *, margin: int = REACH, iterations: int = 12
) -> tuple[float, float, float]:
    """Displacement ``(dy, dx)`` of ``moving`` against ``reference``, and their correlation.

    The correlation is the one after alignment, without its sign. A search that leaves
    ``MAX_SHIFT`` returns a correlation of 0: nothing was found.
    """
    ensure_same_shape(reference, moving, ("reference", "moving"))
    inner = (slice(margin, -margin or None),) * 2
    target = ensure_2d(as_float_image(reference), "reference")[inner].ravel()
    target = target - target.mean()
    shift = np.zeros(2)
    for _ in range(iterations):
        moved = shift_image(moving, *-shift)
        down, right = np.gradient(moved)
        columns = [part[inner].ravel() for part in (moved, down, right)]
        design = np.stack([c - c.mean() for c in columns], axis=1)
        gain, *move = np.linalg.lstsq(design, target, rcond=None)[0]
        if gain == 0:
            return 0.0, 0.0, 0.0
        step = np.clip(np.array(move) / gain, -0.5, 0.5)
        shift = shift + step
        if np.abs(shift).max() > MAX_SHIFT:
            return 0.0, 0.0, 0.0
        if np.abs(step).max() < 1e-3:
            break
    moved = shift_image(moving, *-shift)[inner].ravel()
    moved = moved - moved.mean()
    size = np.sqrt((moved @ moved) * (target @ target))
    return float(shift[0]), float(shift[1]), float(abs(moved @ target) / size) if size else 0.0


@dataclass(frozen=True)
class BandShift:
    """Displacement of a band (pixels, down and right), with its standard error."""

    dy: float
    dx: float
    error: float
    correlation: float
    tiles: int

    @property
    def size(self) -> float:
        """Length of the displacement."""
        return float(np.hypot(self.dy, self.dx))

    def matters(self, threshold: float) -> bool:
        """Whether the shift exceeds ``threshold`` and is at least three standard errors."""
        return self.size > max(threshold, 3.0 * self.error)


def _predict(target: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Least-squares combination of images (last axis) that comes closest to ``target``."""
    design = others.reshape(-1, others.shape[-1])
    design = np.column_stack([design - design.mean(axis=0), np.ones(len(design))])
    weights = np.linalg.lstsq(design, target.ravel(), rcond=None)[0]
    return (design @ weights).reshape(target.shape)


def _tiles(shape: tuple[int, int], tile: int) -> list[tuple[slice, slice]]:
    height, width = shape
    side = min(tile, height // 2, width // 2)
    return [
        (slice(row, row + side), slice(col, col + side))
        for row in range(0, height - side + 1, side)
        for col in range(0, width - side + 1, side)
    ]


def _combine(found: list[tuple[float, float, float]]) -> BandShift | None:
    """Median of the tiles' estimates (``None`` when fewer than four tiles can tell)."""
    values = np.array([f for f in found if f[2] >= MIN_CORRELATION])
    if len(values) < 4:
        return None
    dy, dx, correlation = np.median(values, axis=0)
    scatter = 1.4826 * np.median(np.abs(values[:, :2] - (dy, dx)), axis=0)
    # The median of n values is 1.25 times less certain than their mean.
    error = 1.25 * float(np.hypot(*scatter)) / np.sqrt(len(values))
    return BandShift(float(dy), float(dx), error, float(correlation), len(values))


def measure_common_shift(
    pan_low: np.ndarray, ms: np.ndarray, *, tile: int = TILE
) -> BandShift | None:
    """Displacement of the whole MS image against the PAN degraded to its grid."""
    return _combine(
        [
            estimate_shift(pan_low[cut], _predict(pan_low[cut], ms[cut]))
            for cut in _tiles(pan_low.shape, tile)
        ]
    )


def measure_band_shifts(
    pan_low: np.ndarray, ms: np.ndarray, *, tile: int = TILE
) -> list[BandShift | None]:
    """Displacement of every band against its prediction from the PAN and the other bands."""
    everything = np.dstack([pan_low, ms])
    shifts = []
    for band in range(1, everything.shape[2]):
        others = np.delete(everything, band, axis=2)
        found = []
        for cut in _tiles(pan_low.shape, tile):
            moving = everything[cut][:, :, band]
            found.append(estimate_shift(_predict(moving, others[cut]), moving))
        shifts.append(_combine(found))
    return shifts


@dataclass(frozen=True)
class Alignment:
    """What was measured, and the shifts ``(dy, dx)`` per band that need correcting."""

    common: BandShift | None
    bands: list[BandShift | None]
    corrections: list[tuple[float, float]]
    remaining: list[BandShift | None]

    @property
    def needed(self) -> bool:
        """Whether any band has to move."""
        return any(dy or dx for dy, dx in self.corrections)


def find_shifts(pan_low: np.ndarray, ms: np.ndarray, *, threshold: float = 0.2) -> Alignment:
    """Measure the alignment of an MS image and work out the corrections above ``threshold``."""
    total = np.zeros((ms.shape[2], 2))

    def settle_bands() -> list[BandShift | None]:
        """Correct the worst band until none matters, and return the last measurement."""
        current = measure_band_shifts(pan_low, align_bands(ms, total))
        for _ in range(2 * ms.shape[2]):
            sizes = [s.size if s is not None and s.matters(threshold) else 0.0 for s in current]
            worst = int(np.argmax(sizes))
            if sizes[worst] == 0.0:
                break
            total[worst] += (current[worst].dy, current[worst].dx)
            current = measure_band_shifts(pan_low, align_bands(ms, total))
        return current

    first = measure_band_shifts(pan_low, ms)
    # Bands first: one displaced band alone can make the whole image seem to move.
    remaining = settle_bands()
    common = measure_common_shift(pan_low, align_bands(ms, total))
    if common is not None and common.matters(threshold):
        total += (common.dy, common.dx)
        remaining = settle_bands()
    corrections = [(float(dy), float(dx)) for dy, dx in total]
    return Alignment(common, first, corrections, remaining)


def align_bands(ms: np.ndarray, shifts: Sequence[tuple[float, float]]) -> np.ndarray:
    """Undo the displacement ``(dy, dx)`` of every band; zero leaves a band untouched."""
    if len(shifts) != ms.shape[2]:
        raise ValueError(f"{ms.shape[2]} bands but {len(shifts)} shifts.")
    moved = [
        shift_image(ms[:, :, b], -dy, -dx) if (dy or dx) else ms[:, :, b]
        for b, (dy, dx) in enumerate(shifts)
    ]
    return np.stack(moved, axis=2)
