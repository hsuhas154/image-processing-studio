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
:func:`detect_periodic_peaks` works on the log amplitude spectrum of the Hann-windowed image
(averaged over tiles for large images; :func:`~ipstudio.frequency.fft_engine.analysis_amplitude`).
Every local maximum outside a small guard radius around DC is compared with its *local*
background, as in a constant-false-alarm-rate (CFAR) detector: the cells of the ``15 x 15``
neighbourhood outside the central ``5 x 5`` (which holds the windowed spike's main lobe) give a
median and a robust spread (median absolute deviation). A peak is accepted when it stands more
than ``threshold`` robust standard deviations above that median and at least
``min_contrast_db`` above the 90th percentile of the same cells. The percentile test rejects
points on the spectral ridges of straight edges, which have bright neighbours on both sides.

A local background is essential near DC. There a ring of equal distance from DC mixes the
bright axes and edge ridges of the scene with dark background, so a ring-wide spread is large
and hides genuine spikes: interference stripes with a period of a few tens of pixels sit
exactly there.

When periodic noise is clipped or otherwise distorted (saturated sky, 8-bit storage), the sum
of sinusoids ``A, B, ...`` acquires harmonics and mixing products at integer combinations such
as ``2A`` or ``2A - B``. After the primary peaks are found, only those few positions are
tested, with a lower threshold: looking in a handful of predicted places instead of the whole
spectrum keeps the false-alarm rate low. Peak positions are refined to a fraction of a bin
with a parabola through the log amplitude, so notches can stay narrow.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ipstudio.core.blocks import BlockOperation
from ipstudio.frequency.fft_engine import (
    analysis_amplitude,
    frequency_grid,
    parabolic_offset,
    radial_frequency,
)
from ipstudio.frequency.frequency_filters import (
    FilterFamily,
    FilterSpec,
    apply_transfer,
    filter_reach,
    frequency_memory_model,
)

__all__ = ["DC_CLEARANCE", "NotchFilter", "PeriodicPeak", "detect_periodic_peaks"]

#: A notch's radius is at most its distance from DC divided by this.
DC_CLEARANCE = 4.0
#: Half-sizes of the local-background window and of its excluded core (the spike's main lobe).
_BACKGROUND_HALF = 7
_CORE_HALF = 2
#: Background cells must lie within this many bins of the candidate's distance from DC ...
_ARC_BINS = 3.0
#: ... unless fewer than this many cells qualify.
_MIN_ARC_CELLS = 30
#: Mixing products are searched for among the strongest this many primary peaks.
_MAX_FUNDAMENTALS = 3
#: Amplitudes far below the strongest one (100 dB) count as nothing.
_FLOOR = 1e-5
_DB = 20.0 / np.log(10.0)  # natural-log amplitude to decibels


@dataclass(frozen=True)
class PeriodicPeak:
    """A detected spectral spike.

    Attributes
    ----------
    fu, fv : float
        Vertical and horizontal frequency in cycles per pixel.
    prominence : float
        Height above the local background, in robust standard deviations.
    origin : str
        ``"A"``, ``"B"``, ... for primary peaks (strongest first); an integer combination such
        as ``"2A"`` or ``"2A - B"`` for harmonics and mixing products of distorted noise.
    """

    fu: float
    fv: float
    prominence: float
    origin: str = ""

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
        Notch radius (cutoff of each local high-pass) in cycles per pixel. At each centre it is
        capped at ``1 / DC_CLEARANCE`` of the centre's distance from DC (see :meth:`radii`), so
        no notch reaches DC and the mean brightness is kept.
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
            if fu == 0.0 and fv == 0.0:
                raise ValueError("A notch cannot sit at DC (it would remove the mean).")
        if self.kind not in ("reject", "pass"):
            raise ValueError(f"kind must be 'reject' or 'pass'; got {self.kind!r}.")
        FilterSpec("highpass", self.family, self.radius, self.order)  # validates parameters

    @classmethod
    def from_peaks(cls, peaks: list[PeriodicPeak], radius: float, **kwargs) -> NotchFilter:
        """Notch-reject filter at detected peaks."""
        return cls(centers=tuple((p.fu, p.fv) for p in peaks), radius=radius, **kwargs)

    def radii(self) -> tuple[float, ...]:
        """Radius used at each centre: ``radius``, capped clear of DC.

        A notch at distance ``d`` from DC whose radius approached ``d`` would also attenuate
        DC and the scene's large-scale content (low-frequency interference stripes sit close
        to DC). Capping the radius at ``d / DC_CLEARANCE`` keeps a Gaussian notch's gain at DC
        above ``1 - exp(-DC_CLEARANCE**2 / 2)``, that is 0.9997.
        """
        return tuple(
            min(self.radius, float(np.hypot(fu, fv)) / DC_CLEARANCE) for fu, fv in self.centers
        )

    def response_at(self, fu: np.ndarray, fv: np.ndarray) -> np.ndarray:
        """Evaluate ``H`` at frequencies ``(fu, fv)`` in cycles per pixel (broadcastable arrays).

        Unlike :meth:`transfer` the frequencies need not lie on an FFT grid, so a display can
        zoom in on notches close to DC.
        """
        fu, fv = np.asarray(fu, dtype=np.float64), np.asarray(fv, dtype=np.float64)
        h = np.ones(np.broadcast_shapes(fu.shape, fv.shape))
        for (cu, cv), radius in zip(self.centers, self.radii(), strict=True):
            local = FilterSpec("highpass", self.family, radius, self.order)
            for su, sv in ((cu, cv), (-cu, -cv)):
                h *= local.response(np.hypot(_wrap(fu - su), _wrap(fv - sv)))
        return h if self.kind == "reject" else 1.0 - h

    def transfer(self, shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        """Transfer function on the unshifted FFT grid (``half``: real-FFT grid)."""
        return self.response_at(*frequency_grid(shape, half=half))

    def reach(self, tolerance: float = 1e-3, max_reach: int = 1024) -> int:
        """Return the padding and halo width, from the kernel of the notch-pass part.

        The narrowest notch has the widest kernel, so it sets the scale.
        """
        passing = NotchFilter(self.centers, self.radius, self.family, self.order, "pass")
        return filter_reach(
            passing.transfer, min(self.radii()), tolerance=tolerance, max_reach=max_reach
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


def detect_periodic_peaks(
    image: np.ndarray,
    *,
    guard: float = 0.008,
    threshold: float = 4.0,
    max_peaks: int = 10,
    neighbourhood: int = 5,
    min_spread: float = 0.1,
    tile: int = 1024,
    min_contrast_db: float = 15.0,
    band: Callable[[np.ndarray], np.ndarray] | None = None,
    products: bool = True,
    product_threshold: float = 3.0,
    product_contrast_db: float = 10.0,
    max_order: int = 3,
) -> list[PeriodicPeak]:
    """Find isolated spectral spikes produced by periodic noise.

    Parameters
    ----------
    image : np.ndarray
        Single-band image, or multi-band with ``band``.
    guard : float
        Ignore frequencies closer than this to DC (cycles per pixel), where the largest
        structures of the scene live. Interference stripes tens of pixels apart lie just
        outside the default.
    threshold : float
        Required height above the local background, in robust standard deviations.
    max_peaks : int
        Return at most this many primary peaks (strongest first).
    neighbourhood : int
        Side of the square window in which a peak must be the maximum.
    min_spread : float
        Floor of the local robust spread of the log amplitude. For comparison, the log
        amplitude of a random texture fluctuates with a standard deviation of about 0.64.
    tile : int
        Images larger than this along either axis are analysed with the averaged spectrum of
        ``tile x tile`` windows (Welch); frequencies are then resolved in steps of
        ``1 / tile`` cycles per pixel before refinement.
    min_contrast_db : float
        Isolation test: a peak must exceed the 90th percentile of its local background by this
        many decibels. Periodic-noise spikes stand 20 dB or more above their surroundings;
        points on the spectral ridges of straight edges reach about 5 dB.
    band : callable, optional
        For multi-band input: maps an ``(h, w, B)`` array to the 2-D array to analyse (for
        example luma).
    products : bool
        Also look for harmonics and mixing products of the primary peaks.
    product_threshold, product_contrast_db : float
        Acceptance thresholds at the predicted positions of harmonics and mixing products.
    max_order : int
        Largest total order ``sum |k_i|`` of the combinations ``sum k_i f_i`` searched.

    Returns
    -------
    list of PeriodicPeak
        Primary peaks (strongest first), then harmonics and mixing products; one entry per
        symmetric pair (the member with ``fu > 0``, or ``fu == 0, fv > 0``).
    """
    amplitude, _ = analysis_amplitude(image, tile=tile, band=band)
    # The floor keeps rounding noise quiet. It follows the image, so the result does not depend on
    # its units (reflectances are 10 000 times smaller than the stored numbers).
    floor = _FLOOR * float(amplitude.max())
    if floor == 0.0:
        return []  # a constant image
    log_mag = np.log(amplitude + floor)
    m, n = log_mag.shape
    d = radial_frequency((m, n))
    fu, fv = frequency_grid((m, n))
    half_plane = (fu > 0) | ((fu == 0) & (fv > 0))

    rows, cols = np.nonzero(_local_maximum(log_mag, neighbourhood) & (d >= guard) & half_plane)
    score, contrast = _local_scores(log_mag, rows, cols, min_spread)
    keep = (score > threshold) & (contrast >= min_contrast_db)
    order = np.argsort(score[keep])[::-1][:max_peaks]
    rows, cols, score = rows[keep][order], cols[keep][order], score[keep][order]
    peaks = [
        PeriodicPeak(*_refine(log_mag, int(r), int(c)), float(s), chr(ord("A") + i))
        for i, (r, c, s) in enumerate(zip(rows, cols, score, strict=True))
    ]
    if products and peaks:
        peaks += _mixing_products(
            log_mag,
            peaks[:_MAX_FUNDAMENTALS],
            guard=guard,
            threshold=product_threshold,
            contrast_db=product_contrast_db,
            max_order=max_order,
            min_spread=min_spread,
        )
    return peaks


def _background_offsets() -> tuple[np.ndarray, np.ndarray]:
    """Row and column offsets of the local-background cells (window without its core)."""
    span = np.arange(-_BACKGROUND_HALF, _BACKGROUND_HALF + 1)
    dr, dc = np.meshgrid(span, span, indexing="ij")
    outside = (np.abs(dr) > _CORE_HALF) | (np.abs(dc) > _CORE_HALF)
    return dr[outside], dc[outside]


def _local_scores(
    log_mag: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    min_spread: float,
    chunk: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """CFAR score and isolation contrast (dB) of the given bins against their local background.

    Both use the ``15 x 15`` neighbourhood outside the central ``5 x 5`` (the spike's main
    lobe), but differently:

    * the score compares the bin with the median and robust spread of the cells at about the
      same distance from DC (within ``_ARC_BINS`` bins): a local arc of its ring. Locality
      copes with the scene's direction-dependent structure; staying on the ring removes the
      bias of the spectrum's steep fall-off near DC, where nearer cells are brighter. Where too
      few cells qualify, the whole neighbourhood is used;
    * the contrast compares it with the 90th percentile of the whole neighbourhood, including
      cells nearer to and farther from DC: a point on the radial ridge of a straight edge has
      bright ridge cells there and is rejected.

    Bins are processed in chunks to bound temporary arrays.
    """
    m, n = log_mag.shape
    dr, dc = _background_offsets()
    d = radial_frequency((m, n))
    tolerance = _ARC_BINS / min(m, n)
    score = np.empty(rows.size)
    contrast = np.empty(rows.size)
    for start in range(0, rows.size, chunk):
        r = rows[start : start + chunk]
        c = cols[start : start + chunk]
        cell_rows, cell_cols = (r[:, None] + dr) % m, (c[:, None] + dc) % n
        cells = log_mag[cell_rows, cell_cols]
        on_arc = np.abs(d[cell_rows, cell_cols] - d[r, c][:, None]) <= tolerance
        on_arc[on_arc.sum(axis=1) < _MIN_ARC_CELLS] = True
        arc = np.where(on_arc, cells, np.nan)
        median = np.nanmedian(arc, axis=1)
        spread = np.maximum(
            1.4826 * np.nanmedian(np.abs(arc - median[:, None]), axis=1), min_spread
        )
        value = log_mag[r, c]
        score[start : start + chunk] = (value - median) / spread
        contrast[start : start + chunk] = _DB * (value - np.percentile(cells, 90, axis=1))
    return score, contrast


def _refine(log_mag: np.ndarray, row: int, col: int) -> tuple[float, float]:
    """Sub-bin peak position ``(fu, fv)`` from parabolas along both axes, in the half-plane.

    Offsets below a tenth of a bin are treated as zero, so peaks on an axis (pure horizontal or
    vertical stripes) stay exactly on it instead of drifting across and flipping half-plane.
    """
    m, n = log_mag.shape
    dy = parabolic_offset(
        log_mag[(row - 1) % m, col], log_mag[row, col], log_mag[(row + 1) % m, col]
    )
    dx = parabolic_offset(
        log_mag[row, (col - 1) % n], log_mag[row, col], log_mag[row, (col + 1) % n]
    )
    dy, dx = (0.0 if abs(dy) < 0.1 else dy), (0.0 if abs(dx) < 0.1 else dx)
    fu = float(_wrap(np.asarray((row + dy) / m)))
    fv = float(_wrap(np.asarray((col + dx) / n)))
    if fu < 0 or (fu == 0 and fv < 0):
        fu, fv = -fu, -fv
    return fu, fv


def _mixing_products(
    log_mag: np.ndarray,
    primaries: list[PeriodicPeak],
    *,
    guard: float,
    threshold: float,
    contrast_db: float,
    max_order: int,
    min_spread: float,
) -> list[PeriodicPeak]:
    """Test the integer combinations ``sum k_i f_i`` of the primary peaks (order 2 to max)."""
    m, n = log_mag.shape
    base = np.array([(p.fu, p.fv) for p in primaries])
    letters = [p.origin for p in primaries]
    known = [tuple(f) for f in base]
    found: list[PeriodicPeak] = []
    span = range(-max_order, max_order + 1)
    for k in sorted(itertools.product(span, repeat=len(base)), key=lambda c: sum(map(abs, c))):
        if not 2 <= sum(map(abs, k)) <= max_order or _leading_sign(k) < 0:
            continue  # -k gives the same pair as k
        fu, fv = (float(v) for v in _wrap(np.asarray(k) @ base))
        if np.hypot(fu, fv) < guard or _near_any((fu, fv), known, m, n):
            continue
        row, col = _best_bin_near(log_mag, round(fu * m) % m, round(fv * n) % n)
        score, contrast = _local_scores(log_mag, np.array([row]), np.array([col]), min_spread)
        if score[0] > threshold and contrast[0] >= contrast_db:
            # Distortion puts products exactly at the combination: more accurate than
            # refining a weak peak on its own.
            position = (fu, fv) if fu > 0 or (fu == 0 and fv > 0) else (-fu, -fv)
            known.append(position)
            found.append(PeriodicPeak(*position, float(score[0]), _combination(k, letters)))
    return found


def _leading_sign(k: tuple[int, ...]) -> int:
    """Sign of the first non-zero coefficient."""
    return next((1 if v > 0 else -1 for v in k if v), 0)


def _near_any(f: tuple[float, float], known: list[tuple[float, float]], m: int, n: int) -> bool:
    """Tell whether ``f`` (or its mirror) lies within two bins of a known peak."""
    for ku, kv in known:
        for su, sv in ((ku, kv), (-ku, -kv)):
            if (
                abs(_wrap(np.asarray(f[0] - su))) * m <= 2
                and abs(_wrap(np.asarray(f[1] - sv))) * n <= 2
            ):
                return True
    return False


def _best_bin_near(log_mag: np.ndarray, row: int, col: int) -> tuple[int, int]:
    """Brightest bin of the 3 x 3 neighbourhood (predicted positions are rounded)."""
    m, n = log_mag.shape
    options = [((row + a) % m, (col + b) % n) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return max(options, key=lambda rc: log_mag[rc])


def _combination(k: tuple[int, ...], letters: list[str]) -> str:
    """Readable label such as ``"2A - B"`` for the coefficients ``k``."""
    terms = []
    for coefficient, letter in zip(k, letters, strict=True):
        if coefficient:
            size = abs(coefficient)
            term = f"{size if size > 1 else ''}{letter}"
            sign = "-" if coefficient < 0 else "+"
            terms.append((sign, term))
    text = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sign, term in terms[1:]:
        text += f" {sign} {term}"
    return text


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
