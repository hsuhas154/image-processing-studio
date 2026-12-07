r"""Notch filters for periodic noise, with automatic detection of noise peaks.

Periodic noise (detector striping in push-broom sensors, interference patterns, scan-line
artefacts) is a sum of sinusoids. Each sinusoid of frequency ``(u0, v0)`` puts a pair of
isolated spikes at ``(u0, v0)`` and ``(-u0, -v0)`` in the spectrum, far above the smooth,
radially decaying spectrum of natural scenes. A notch-reject filter removes small
neighbourhoods around those spikes and leaves everything else untouched:

.. math::

    H_{NR}(u, v) = \prod_{k} H_{hp}(D_k(u, v))\, H_{hp}(D_{-k}(u, v))

where ``D_k`` is the distance to the k-th notch centre and ``H_hp`` a Gaussian, Butterworth or
ideal high-pass with cutoff equal to the notch radius. Including both members of each pair
keeps ``H(u, v) = H(-u, -v)``, so the output stays real. The notch-pass filter
``1 - H_NR`` isolates the noise pattern itself.

Detection
---------
:func:`detect_periodic_peaks` windows the image (Hann) to suppress the cross-shaped leakage of
non-periodic image borders, takes the log magnitude spectrum, subtracts a radial background
(the median log magnitude in rings of equal distance from DC, which follows the natural
``1/f`` fall-off) and keeps local maxima that stand out by more than ``k`` robust standard
deviations (median absolute deviation) outside a guard radius around DC.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ipstudio.core.blocks import BlockOperation
from ipstudio.core.validation import as_float_image, ensure_2d
from ipstudio.frequency.fft_engine import (
    averaged_power_spectrum,
    frequency_grid,
    radial_frequency,
    windowed_amplitude,
)
from ipstudio.frequency.frequency_filters import (
    FilterFamily,
    FilterSpec,
    apply_transfer,
    filter_reach,
    frequency_memory_model,
)

__all__ = ["NotchFilter", "PeriodicPeak", "detect_periodic_peaks", "detection_amplitude"]


@dataclass(frozen=True)
class PeriodicPeak:
    """A detected spectral spike: frequency in cycles per pixel and prominence."""

    fu: float
    fv: float
    prominence: float

    @property
    def period_pixels(self) -> float:
        """Spatial period of the corresponding sinusoid in pixels."""
        return 1.0 / float(np.hypot(self.fu, self.fv))


@dataclass(frozen=True)
class NotchFilter:
    """Notch-reject (or notch-pass) filter at symmetric pairs of frequencies.

    Attributes
    ----------
    centers : tuple of (fu, fv)
        Notch centres in cycles per pixel; the symmetric partner ``(-fu, -fv)`` of each is
        added automatically.
    radius : float
        Notch radius (cutoff of each local high-pass) in cycles per pixel.
    family : {"ideal", "gaussian", "butterworth"}
        Notch profile.
    order : int
        Butterworth order.
    kind : {"reject", "pass"}
        Remove the notches (default) or keep only them.
    """

    centers: tuple[tuple[float, float], ...]
    radius: float
    family: FilterFamily = "gaussian"
    order: int = 2
    kind: Literal["reject", "pass"] = "reject"

    def __post_init__(self) -> None:
        if not self.centers:
            raise ValueError("A notch filter needs at least one centre.")
        if not 0.0 < self.radius < 0.5:
            raise ValueError(f"radius must lie in (0, 0.5) cycles per pixel; got {self.radius}.")
        for fu, fv in self.centers:
            if not (-0.5 <= fu <= 0.5 and -0.5 <= fv <= 0.5):
                raise ValueError(f"Notch centre ({fu}, {fv}) is outside [-0.5, 0.5].")
        if self.kind not in ("reject", "pass"):
            raise ValueError(f"kind must be 'reject' or 'pass'; got {self.kind!r}.")
        FilterSpec("highpass", self.family, self.radius, self.order)  # validates parameters

    @classmethod
    def from_peaks(cls, peaks: list[PeriodicPeak], radius: float, **kwargs) -> NotchFilter:
        """Notch-reject filter at detected peaks."""
        return cls(centers=tuple((p.fu, p.fv) for p in peaks), radius=radius, **kwargs)

    def transfer(self, shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        """Transfer function on the unshifted FFT grid (``half``: real-FFT grid)."""
        fu, fv = frequency_grid(shape, half=half)
        local = FilterSpec("highpass", self.family, self.radius, self.order)
        h = np.ones((fu.shape[0], fv.shape[1]))
        for cu, cv in self.centers:
            for su, sv in ((cu, cv), (-cu, -cv)):
                du = _wrap(fu - su)
                dv = _wrap(fv - sv)
                h *= local.response(np.hypot(du, dv))
        return h if self.kind == "reject" else 1.0 - h

    def reach(self, tolerance: float = 1e-3, max_reach: int = 1024) -> int:
        """Return the padding and halo width, from the kernel of the notch-pass part."""
        passing = NotchFilter(self.centers, self.radius, self.family, self.order, "pass")
        return filter_reach(
            passing.transfer, self.radius, tolerance=tolerance, max_reach=max_reach
        )[0]

    def apply(self, image: np.ndarray, tolerance: float = 1e-3) -> np.ndarray:
        """Filter every band of ``image`` with padding equal to the reach."""
        return apply_transfer(image, self.transfer, pad=self.reach(tolerance))

    def operation(self, tolerance: float = 1e-3) -> BlockOperation:
        """Block operation for full-scene processing."""
        reach = self.reach(tolerance)
        return BlockOperation(
            func=lambda block: apply_transfer(block, self.transfer, pad=reach),
            halo=reach,
            name=f"notch_{self.kind}_{len(self.centers)}",
            memory=frequency_memory_model(reach),
        )


def detection_amplitude(
    image: np.ndarray,
    *,
    tile: int = 1024,
    band: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, str]:
    """Amplitude spectrum that :func:`detect_periodic_peaks` analyses, and how it was made.

    Images larger than ``tile`` along either axis use the square-root of the averaged power
    spectrum of Hann-windowed tiles (Welch); smaller ones one Hann-windowed FFT of the whole
    image. Displays that claim to show "the spectrum the detector examined" must use this.

    Returns
    -------
    amplitude : np.ndarray
        Unshifted amplitude spectrum.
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


def detect_periodic_peaks(
    image: np.ndarray,
    *,
    guard: float = 0.02,
    threshold: float = 6.0,
    max_peaks: int = 10,
    neighbourhood: int = 5,
    min_spread: float = 0.1,
    tile: int = 1024,
    min_contrast_db: float = 15.0,
    band: Callable[[np.ndarray], np.ndarray] | None = None,
) -> list[PeriodicPeak]:
    """Find isolated spectral spikes produced by periodic noise.

    Parameters
    ----------
    image : np.ndarray
        Single-band image.
    guard : float
        Ignore frequencies closer than this to DC (cycles per pixel): the low-frequency
        content of the scene itself lives there.
    threshold : float
        Required prominence above the radial background, in robust standard deviations.
    max_peaks : int
        Return at most this many peaks (strongest first).
    neighbourhood : int
        Side of the square window in which a peak must be the maximum.
    tile : int
        Images larger than this along either axis are analysed with the averaged spectrum of
        ``tile x tile`` windows (Welch), which bounds memory and suppresses texture noise;
        frequencies are then resolved in steps of ``1 / tile`` cycles per pixel.
    band : callable, optional
        For multi-band input: maps an ``(h, w, B)`` array to the 2-D array to analyse (for
        example luma). Applied per tile for large images.
    min_contrast_db : float
        Isolation test: a peak must exceed the 90th percentile of its surroundings by this
        many decibels. Periodic-noise spikes stand 25 dB or more above their surroundings;
        points on the spectral ridges of straight edges reach about 5 dB.
    min_spread : float
        Floor of the per-ring spread of the log magnitude. For comparison, the log magnitude
        of a random texture fluctuates with a standard deviation of about 0.64 (log of a
        Rayleigh variable).

    Returns
    -------
    list of PeriodicPeak
        One entry per symmetric pair (the member with ``fu > 0``, or ``fu == 0, fv > 0``).
    """
    amplitude, _ = detection_amplitude(image, tile=tile, band=band)
    if max(np.asarray(image).shape[:2]) > tile:
        log_mag = 0.5 * np.log1p(amplitude**2)  # log of the averaged power's amplitude
    else:
        log_mag = np.log1p(amplitude)
    m, n = log_mag.shape

    # Radial background: per ring of equal distance from DC, the median log magnitude and a
    # robust spread (median absolute deviation). The spread is floored because rings with no
    # scene content (beyond the optics' cut-off) have a near-zero spread.
    d = radial_frequency((m, n))
    rings = np.minimum((d / d.max() * 256).astype(int), 255)
    centre = np.zeros(256)
    spread = np.full(256, min_spread)
    for ring in np.unique(rings):
        values = log_mag[rings == ring]
        centre[ring] = np.median(values)
        spread[ring] = max(1.4826 * np.median(np.abs(values - centre[ring])), min_spread)
    score = (log_mag - centre[rings]) / spread[rings]

    fu, fv = frequency_grid((m, n))
    fu_full = np.broadcast_to(fu, (m, n))
    fv_full = np.broadcast_to(fv, (m, n))
    half_plane = (fu_full > 0) | ((fu_full == 0) & (fv_full > 0))
    # Candidates are chosen by score, but located on the spectrum itself: normalizing by ring
    # would otherwise pull the maximum towards a neighbouring ring with a smaller spread.
    mask = _local_maximum(log_mag, neighbourhood) & (score > threshold) & (d >= guard) & half_plane

    rows, cols = np.nonzero(mask)
    contrast = np.array(
        [_local_contrast_db(log_mag, r, c) for r, c in zip(rows, cols, strict=True)]
    )
    keep = contrast >= min_contrast_db if contrast.size else np.zeros(0, dtype=bool)
    rows, cols = rows[keep], cols[keep]
    prominence = score[rows, cols]
    order = np.argsort(prominence)[::-1][:max_peaks]
    return [
        PeriodicPeak(
            float(fu_full[rows[i], cols[i]]), float(fv_full[rows[i], cols[i]]), float(prominence[i])
        )
        for i in order
    ]


def _local_contrast_db(log_mag: np.ndarray, row: int, col: int, half: int = 7) -> float:
    """Height of a log-amplitude value above the 90th percentile of its surroundings, in dB.

    The surroundings are the ``15 x 15`` neighbourhood without the central ``5 x 5`` (the main
    lobe of a windowed spike). Using a high percentile rather than the median rejects points
    on ridges (the spectral lines of straight edges such as roads): a ridge point has bright
    ridge pixels on both sides, an isolated spike only background.
    """
    m, n = log_mag.shape
    window = log_mag[
        np.ix_(np.arange(row - half, row + half + 1) % m, np.arange(col - half, col + half + 1) % n)
    ].copy()
    window[half - 2 : half + 3, half - 2 : half + 3] = np.nan
    return float(20.0 / np.log(10.0) * (log_mag[row, col] - np.nanpercentile(window, 90)))


def _wrap(delta: np.ndarray) -> np.ndarray:
    """Frequency differences wrapped to [-0.5, 0.5): the spectrum is periodic."""
    return (delta + 0.5) % 1.0 - 0.5


def _local_maximum(values: np.ndarray, size: int) -> np.ndarray:
    """Mark values that are the maximum of their ``size x size`` periodic neighbourhood."""
    half = size // 2
    best = values.copy()
    for dr in range(-half, half + 1):
        for dc in range(-half, half + 1):
            if dr or dc:
                best = np.maximum(best, np.roll(values, (dr, dc), axis=(0, 1)))
    return values >= best
