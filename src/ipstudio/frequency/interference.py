r"""Removal of periodic interference: fitted sinusoids subtracted with optimum local weights.

A notch filter removes the energy at the noise frequencies, which is exact only when the noise
is a perfect sinusoid of constant amplitude. Real noisy images break that assumption in two
ways. Where the image is clipped (white sky, black shadows) the stripes are partly cut off, so
their local amplitude is smaller than elsewhere and a uniform correction overshoots. And the
correction near the borders depends on how the image is padded, which never continues a
sinusoid exactly.

*Optimum notch filtering* (Gonzalez and Woods) subtracts a weighted noise estimate ``eta``,

.. math::

    \hat f(x, y) = g(x, y) - w(x, y)\, \eta(x, y), \qquad
    w = \frac{\overline{g \eta} - \bar g\, \bar\eta}{\overline{\eta^2} - \bar\eta^2},

where bars are means over a neighbourhood: the weight that minimises the local variance of the
result. The textbook takes ``eta`` from a notch-pass filter. Here ``eta`` is a least-squares
fit of sinusoids at the detected frequencies (amplitude and phase per band), which continues
exactly up to the borders; the local weight then follows amplitude changes such as clipping.

The fit is accumulated block by block through its normal equations (a ``(2K+1)`` square
matrix for ``K`` frequencies), so it works on rasters of any size. A sinusoid fitted with a
slightly wrong frequency drifts out of phase across a large image, so each primary frequency
is first refined to the maximum of the windowed periodogram (the maximum-likelihood estimate
for a sinusoid in noise).

Clipped pixels (saturated white, crushed black) have lost their true value: a pixel stored as
white only tells that ``f + eta`` was at least the clip level, so ``f >= level - eta``. They
are restored as missing data. Near clipping the weight is blended towards 1 (clipped pixels
corrupt the local covariance), the noise is subtracted from the unclipped pixels, and each
clipped pixel is filled from unclipped neighbours on the same side of the range (normalized
convolution, so a white sky is never filled from a dark tower next to it), never beyond its
bound. Lossy compression softens clipping into a band of a few levels, which
:func:`detect_clipping` finds from the histogram.

The mean brightness is kept: the model's constant term is fitted but not subtracted, and the
weights are bounded.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from ipstudio.core.blocks import (
    ArraySource,
    BlockOperation,
    BlockSource,
    MemoryModel,
    Window,
    block_grid,
    run_blocks,
)
from ipstudio.frequency.fft_engine import parabolic_offset
from ipstudio.frequency.notch import NotchFilter, PeriodicPeak

__all__ = [
    "ClipLevels",
    "InterferenceRemoval",
    "SinusoidModel",
    "detect_clipping",
    "fit_sinusoids",
    "optimum_window",
    "refine_frequencies",
    "remove_interference",
]

Frequency = tuple[float, float]

#: Block size of the fitting passes (bounds the basis arrays to a few tens of megabytes).
FIT_BLOCK = 512
#: Optimum weights are clipped to ``[0, MAX_WEIGHT]``: a weight far above 1 would mean the
#: estimate correlates with scene content rather than with the noise.
MAX_WEIGHT = 1.5
#: Near clipping the weight moves to 1 in proportion to the local clipped fraction times this.
CLIP_BLEND = 4.0
#: A histogram end is clipping when it holds this fraction of pixels and ``CLIP_PEAK`` times
#: the typical count of the nearby levels; the band extends while counts exceed ``CLIP_TAIL``
#: times that typical count (lossy compression softens clipping into a few levels).
CLIP_FRACTION = 0.005
CLIP_PEAK = 5.0
CLIP_TAIL = 1.2


def _complex_axes(frequencies: Sequence[Frequency], window: Window):
    """Per-frequency complex exponentials along rows and columns of ``window``.

    ``exp(2 pi i (fu y + fv x)) = exp(2 pi i fu y) exp(2 pi i fv x)``: the 2-D basis is an
    outer product, so a pattern of ``K`` sinusoids is one ``(h, K) @ (K, w)`` matrix product.
    """
    row, col, height, width = window
    f = np.asarray(frequencies, dtype=np.float64).reshape(-1, 2)
    y = np.arange(row, row + height, dtype=np.float64)
    x = np.arange(col, col + width, dtype=np.float64)
    rows = np.exp(2j * np.pi * np.outer(y, f[:, 0]))  # (h, K)
    cols = np.exp(2j * np.pi * np.outer(f[:, 1], x))  # (K, w)
    return rows, cols


def _basis(frequencies: Sequence[Frequency], window: Window) -> np.ndarray:
    """Real basis ``(h * w, 2K)``: cos and sin of each frequency, interleaved."""
    rows, cols = _complex_axes(frequencies, window)
    k = rows.shape[1]
    waves = rows.T[:, :, None] * cols[:, None, :]  # (K, h, w)
    basis = np.empty((rows.shape[0] * cols.shape[1], 2 * k))
    basis[:, 0::2] = waves.real.reshape(k, -1).T
    basis[:, 1::2] = waves.imag.reshape(k, -1).T
    return basis


@dataclass(frozen=True)
class SinusoidModel:
    """Sum of sinusoids per band: ``eta_b = sum_k c_bk cos(theta_k) + s_bk sin(theta_k)``.

    Attributes
    ----------
    frequencies : tuple of (fu, fv)
        Frequencies in cycles per pixel, in image coordinates.
    coefficients : tuple of tuple of float
        Per band, ``(c_1, s_1, c_2, s_2, ...)``.
    """

    frequencies: tuple[Frequency, ...]
    coefficients: tuple[tuple[float, ...], ...]

    @property
    def bands(self) -> int:
        """Number of bands."""
        return len(self.coefficients)

    def amplitudes(self) -> np.ndarray:
        """Amplitude of every component, ``(bands, K)``."""
        c = np.asarray(self.coefficients)
        return np.hypot(c[:, 0::2], c[:, 1::2])

    def pattern(self, window: Window) -> np.ndarray:
        """Evaluate the noise over ``window``: ``(h, w)`` for one band, else ``(h, w, b)``."""
        rows, cols = _complex_axes(self.frequencies, window)
        c = np.asarray(self.coefficients)
        # c cos(t) + s sin(t) = Re((c - i s) e^{i t})
        planes = [((rows * (cb[0::2] - 1j * cb[1::2])) @ cols).real for cb in c]
        return planes[0] if len(planes) == 1 else np.stack(planes, axis=2)

    def __repr__(self) -> str:
        freqs = ", ".join(f"({fu:.6f}, {fv:.6f})" for fu, fv in self.frequencies)
        amps = np.round(self.amplitudes(), 3).tolist()
        return f"SinusoidModel(frequencies=[{freqs}], amplitudes={amps})"


def _as_source(image: np.ndarray | BlockSource) -> BlockSource:
    return ArraySource(np.asarray(image)) if isinstance(image, np.ndarray) else image


def _valid(data: np.ndarray, nodata: float | None) -> np.ndarray:
    """Flattened mask of pixels that are not nodata in every band."""
    if nodata is None:
        return np.ones(data.shape[0] * data.shape[1], dtype=bool)
    invalid = data == nodata if data.ndim == 2 else np.all(data == nodata, axis=2)
    return ~invalid.ravel()


def _reduce(source: BlockSource, consume: Callable[[Window, np.ndarray], None], workers: int):
    """One pass over ``source`` in ``FIT_BLOCK`` blocks, passing each window and its data."""
    height, width = source.shape
    run_blocks(
        block_grid(height, width, FIT_BLOCK, 0),
        lambda block: source.read(block.read_window),
        lambda block, data: consume(block.read_window, data),
        workers=workers,
    )


def fit_sinusoids(
    image: np.ndarray | BlockSource,
    frequencies: Sequence[Frequency],
    *,
    clip: ClipLevels | None = None,
    clip_window: int = 0,
    nodata: float | None = None,
    workers: int = 1,
) -> SinusoidModel:
    """Least-squares fit of sinusoids at fixed frequencies, per band, in one streaming pass.

    The design matrix ``D`` holds a constant and the cos and sin of every frequency; the
    normal equations ``D^T W D c = D^T W g`` are accumulated block by block, so memory does not
    grow with the image. The constant absorbs the mean and is not part of the model.

    With ``clip``, each pixel is weighted by ``(1 - p)^2``, where ``p`` is the fraction of
    clipped pixels in its ``clip_window`` neighbourhood. Clipping distorts the noise there (it
    creates harmonics and mixing products with their own phases), and clipped pixels are
    restored separately; the model should describe the unclipped image. The weight depends on
    the neighbourhood, not on the pixel's own value: selecting pixels by value biases the fit
    (in a white sky only the stripes' troughs survive clipping).
    """
    if not frequencies:
        raise ValueError("At least one frequency is needed.")
    source = _as_source(image)
    k = len(frequencies)
    gram = np.zeros((2 * k + 1, 2 * k + 1))
    moments: np.ndarray | None = None
    weighted = clip is not None and clip.clipped and clip_window > 1

    def consume(window: Window, data: np.ndarray) -> None:
        nonlocal moments
        keep = _valid(data, nodata)
        design = np.empty((keep.sum(), 2 * k + 1))
        design[:, :-1] = _basis(frequencies, window)[keep]
        design[:, -1] = 1.0
        values = data.reshape(data.shape[0] * data.shape[1], -1)[keep]
        if weighted:
            low, high = clip.masks(data)
            clipped = (low | high) if data.ndim == 2 else np.any(low | high, axis=2)
            share = uniform_filter(clipped.astype(np.float64), clip_window, mode="reflect")
            weight = ((1.0 - share) ** 2).ravel()[keep]
            gram[:] += design.T @ (design * weight[:, None])
            block_moments = design.T @ (values * weight[:, None])
        else:
            gram[:] += design.T @ design
            block_moments = design.T @ values  # (2K+1, bands)
        moments = block_moments if moments is None else moments + block_moments

    _reduce(source, consume, workers)
    if moments is None or gram[-1, -1] == 0:
        raise ValueError("No valid pixels to fit.")
    solution = np.linalg.lstsq(gram, moments, rcond=None)[0]  # (2K+1, bands)
    coefficients = tuple(tuple(float(v) for v in band[:-1]) for band in solution.T)
    return SinusoidModel(tuple((float(fu), float(fv)) for fu, fv in frequencies), coefficients)


def refine_frequencies(
    image: np.ndarray | BlockSource,
    frequencies: Sequence[Frequency],
    *,
    span_bins: float = 1.0,
    points: int = 17,
    iterations: int = 3,
    nodata: float | None = None,
    workers: int = 1,
) -> list[Frequency]:
    """Refine each frequency to the maximum of the windowed periodogram around it.

    For a sinusoid in noise, the frequency maximising the periodogram
    ``|sum w(y, x) g(y, x) exp(-2 pi i (u y + v x))|^2`` is the maximum-likelihood estimate.
    It is evaluated on a ``points x points`` grid spanning ``+-span_bins`` frequency bins
    around the current estimate, the maximum is refined with parabolas, and the grid shrinks
    eightfold at each iteration. Clipping lowers the noise amplitude locally but does not move
    the maximum, unlike estimates from local phases. The window ``w`` is a separable Hann
    window and the weighted mean is removed, so the image's mean does not leak in.

    Thanks to the separable exponentials a whole grid costs two small matrix products per
    block, in one pass over the image per iteration.
    """
    source = _as_source(image)
    height, width = source.shape
    current = [(float(fu), float(fv)) for fu, fv in frequencies]
    step_u, step_v = 2 * span_bins / ((points - 1) * height), 2 * span_bins / ((points - 1) * width)
    offsets = np.arange(points) - (points - 1) / 2
    for _ in range(iterations):
        grids = [(fu + offsets * step_u, fv + offsets * step_v) for fu, fv in current]
        power = _periodogram_grids(source, grids, nodata, workers)
        refined = []
        for (us, vs), p in zip(grids, power, strict=True):
            i, j = np.unravel_index(int(np.argmax(p)), p.shape)
            di = parabolic_offset(*p[max(i - 1, 0) : i + 2, j]) if 0 < i < points - 1 else 0.0
            dj = parabolic_offset(*p[i, max(j - 1, 0) : j + 2]) if 0 < j < points - 1 else 0.0
            fu, fv = float(us[i] + di * step_u), float(vs[j] + dj * step_v)
            # Stripes along an axis stay exactly on it (offsets below a tenth of a bin).
            refined.append(
                (0.0 if abs(fu) * height < 0.1 else fu, 0.0 if abs(fv) * width < 0.1 else fv)
            )
        current = refined
        step_u, step_v = step_u / 8, step_v / 8
    return current


def _periodogram_grids(
    source: BlockSource,
    grids: list[tuple[np.ndarray, np.ndarray]],
    nodata: float | None,
    workers: int,
) -> list[np.ndarray]:
    """Hann-windowed periodogram (summed over bands) on each ``(u values, v values)`` grid.

    Accumulates ``S_b(u, v) = sum w g_b e^{-i theta}`` and ``L(u, v) = sum w e^{-i theta}``;
    the periodogram of the mean-removed image is ``|S_b - mean_b L|^2``.
    """
    height, width = source.shape
    hann_rows = np.hanning(height)
    hann_cols = np.hanning(width)
    bands = 1 if source.read((0, 0, 1, 1)).ndim == 2 else source.read((0, 0, 1, 1)).shape[2]
    sums = [np.zeros((bands, len(us), len(vs)), dtype=np.complex128) for us, vs in grids]
    leak = [np.zeros((len(us), len(vs)), dtype=np.complex128) for us, vs in grids]
    weighted_sum = np.zeros(bands)
    weight_sum = 0.0

    def consume(window: Window, data: np.ndarray) -> None:
        nonlocal weight_sum
        row, col, h, w = window
        weight = hann_rows[row : row + h, None] * hann_cols[None, col : col + w]
        weight = weight * _valid(data, nodata).reshape(h, w)
        weighted = (data if data.ndim == 3 else data[:, :, None]) * weight[:, :, None]
        weighted_sum[:] += weighted.sum(axis=(0, 1))
        weight_sum += float(weight.sum())
        y = np.arange(row, row + h, dtype=np.float64)
        x = np.arange(col, col + w, dtype=np.float64)
        for k, (us, vs) in enumerate(grids):
            rows = np.exp(-2j * np.pi * np.outer(us, y))  # (Nu, h)
            cols = np.exp(-2j * np.pi * np.outer(x, vs))  # (w, Nv)
            across = (rows @ weighted.reshape(h, -1)).reshape(len(us), w, -1)  # (Nu, w, b)
            sums[k] += np.einsum("uwb,wv->buv", across, cols, optimize=True)
            leak[k] += rows @ weight @ cols

    _reduce(source, consume, workers)
    mean = weighted_sum / weight_sum
    return [
        np.sum(np.abs(s - mean[:, None, None] * lk[None]) ** 2, axis=0)
        for s, lk in zip(sums, leak, strict=True)
    ]


def optimum_window(
    frequencies: Sequence[Frequency], *, smallest: int = 31, largest: int = 255
) -> int:
    """Odd window side covering at least one period of the slowest component (plus 10%)."""
    longest = max(1.0 / float(np.hypot(fu, fv)) for fu, fv in frequencies)
    size = int(np.clip(np.ceil(1.1 * longest), smallest, largest))
    return size if size % 2 else size + 1


@dataclass(frozen=True)
class ClipLevels:
    """Clipping of an image: values ``<= low`` or ``>= high`` lost their true value.

    ``None`` means that end of the range is not clipped. The fractions are the share of valid
    pixels in each clipped band (for reporting).
    """

    low: float | None = None
    high: float | None = None
    low_fraction: float = 0.0
    high_fraction: float = 0.0

    @property
    def clipped(self) -> bool:
        """Whether either end is clipped."""
        return self.low is not None or self.high is not None

    def masks(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Boolean masks of low- and high-clipped pixels of ``data``."""
        low = data <= self.low if self.low is not None else np.zeros(data.shape, dtype=bool)
        high = data >= self.high if self.high is not None else np.zeros(data.shape, dtype=bool)
        return low, high


def _source_dtype(source: BlockSource) -> np.dtype:
    """Return the data type of a source (``ArraySource`` and ``RasterSource`` expose it)."""
    dtype = getattr(source, "dtype", None)
    return np.dtype(dtype) if dtype is not None else np.dtype(np.float64)


def detect_clipping(
    image: np.ndarray | BlockSource, *, nodata: float | None = None, workers: int = 1
) -> ClipLevels:
    """Find clipping at either end of the value range (two passes over the image).

    Integer data: an exact histogram. An end is clipped when its level holds at least
    ``CLIP_FRACTION`` of the pixels and ``CLIP_PEAK`` times the typical count of the nearby
    levels; the band then extends inwards while counts stay above ``CLIP_TAIL`` times that
    typical count. Floating-point data: an end is clipped when the extreme value itself holds
    ``CLIP_FRACTION`` of the pixels.
    """
    source = _as_source(image)
    low, high, total = np.inf, -np.inf, 0

    def bounds(window: Window, data: np.ndarray) -> None:
        nonlocal low, high, total
        values = data[_valid(data, nodata).reshape(data.shape[:2])]
        if values.size:
            low, high = min(low, float(values.min())), max(high, float(values.max()))
            total += values.size

    _reduce(source, bounds, workers)
    if total == 0 or not high > low:
        return ClipLevels()
    if not np.issubdtype(_source_dtype(source), np.integer):
        at_low = at_high = 0

        def extremes(window: Window, data: np.ndarray) -> None:
            nonlocal at_low, at_high
            values = data[_valid(data, nodata).reshape(data.shape[:2])]
            at_low += int(np.count_nonzero(values == low))
            at_high += int(np.count_nonzero(values == high))

        _reduce(source, extremes, workers)
        lo_ok, hi_ok = at_low / total >= CLIP_FRACTION, at_high / total >= CLIP_FRACTION
        return ClipLevels(
            low if lo_ok else None,
            high if hi_ok else None,
            at_low / total if lo_ok else 0.0,
            at_high / total if hi_ok else 0.0,
        )

    offset = int(low)
    counts = np.zeros(int(high) - offset + 1, dtype=np.int64)

    def histogram(window: Window, data: np.ndarray) -> None:
        values = data[_valid(data, nodata).reshape(data.shape[:2])]
        counts[:] += np.bincount(values.astype(np.int64).ravel() - offset, minlength=counts.size)

    _reduce(source, histogram, workers)
    shares = counts / total

    def band(order: np.ndarray) -> tuple[int, float] | None:
        typical = float(np.median(order[10:40])) if order.size > 40 else 0.0
        if order[0] < CLIP_FRACTION or order[0] < CLIP_PEAK * typical:
            return None
        width = 1
        while width < min(order.size, 32) and order[width] > CLIP_TAIL * typical:
            width += 1
        return width - 1, float(order[:width].sum())

    low_band, high_band = band(shares), band(shares[::-1])
    return ClipLevels(
        offset + low_band[0] if low_band else None,
        offset + counts.size - 1 - high_band[0] if high_band else None,
        low_band[1] if low_band else 0.0,
        high_band[1] if high_band else 0.0,
    )


def _remove_band(
    g: np.ndarray,
    eta: np.ndarray,
    size: int,
    floor: float,
    clip: ClipLevels,
    sigma: float,
    spread: float,
) -> np.ndarray:
    """Optimum subtraction for one band, with restoration of clipped pixels."""
    mean_g = uniform_filter(g, size, mode="reflect")
    mean_e = uniform_filter(eta, size, mode="reflect")
    cov = uniform_filter(g * eta, size, mode="reflect") - mean_g * mean_e
    var = uniform_filter(eta * eta, size, mode="reflect") - mean_e * mean_e
    weight = np.where(var > floor, np.clip(cov / np.maximum(var, 1e-300), 0.0, MAX_WEIGHT), 0.0)
    low, high = clip.masks(g)
    clipped = low | high
    if not clipped.any() or sigma <= 0:
        return g - weight * eta
    # Clipped pixels corrupt the local covariance: move the weight towards 1 there.
    blend = np.minimum(
        1.0, CLIP_BLEND * uniform_filter(clipped.astype(np.float64), size, mode="reflect")
    )
    weight = (1.0 - blend) * weight + blend
    restored = g - weight * eta
    valid = ~clipped
    for mask, level, side in ((high, clip.high, 1.0), (low, clip.low, -1.0)):
        if level is None or not mask.any():
            continue
        # Fill from unclipped neighbours on the same side of the range only.
        source = valid & (side * (restored - level) > -2.0 * spread)
        total = gaussian_filter(np.where(source, restored, 0.0), sigma, mode="reflect")
        weights = gaussian_filter(source.astype(np.float64), sigma, mode="reflect")
        bound = level - eta  # the true value is at least (white) or at most (black) this
        fill = np.where(weights > 1e-3, total / np.maximum(weights, 1e-12), bound)
        limit = np.maximum(fill, bound) if side > 0 else np.minimum(fill, bound)
        restored[mask] = limit[mask]
    return restored


@dataclass(frozen=True)
class InterferenceRemoval:
    """Optimum subtraction of a fitted sinusoid model of periodic noise.

    Attributes
    ----------
    notch : NotchFilter
        Notches at the same frequencies: used to draw the transfer function and spectra (the
        frequencies the removal acts on) and as the plain frequency-domain alternative.
    model : SinusoidModel
        Fitted noise.
    window : int
        Side of the neighbourhood of the optimum weights (odd).
    clip : ClipLevels
        Clipping of the input; clipped pixels are restored when ``fill_sigma > 0``.
    fill_sigma : float
        Gaussian width (pixels) of the fill of clipped pixels; 0 disables restoration.
    """

    notch: NotchFilter
    model: SinusoidModel
    window: int
    clip: ClipLevels = ClipLevels()
    fill_sigma: float = 0.0

    @property
    def centers(self) -> tuple[Frequency, ...]:
        """Noise frequencies (one per symmetric pair)."""
        return self.model.frequencies

    def transfer(self, shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        """Notch transfer at the noise frequencies (for display)."""
        return self.notch.transfer(shape, half=half)

    def response_at(self, fu: np.ndarray, fv: np.ndarray) -> np.ndarray:
        """Notch gain at arbitrary frequencies (for zoomed displays)."""
        return self.notch.response_at(fu, fv)

    @property
    def restores_clipping(self) -> bool:
        """Whether clipped pixels are restored."""
        return self.clip.clipped and self.fill_sigma > 0

    def reach(self, tolerance: float = 1e-3) -> int:
        """Halo: half the weight window, plus the fill's Gaussian support when restoring."""
        fill = int(4.0 * self.fill_sigma + 0.5) if self.restores_clipping else 0
        return self.window // 2 + fill

    def operation(self) -> BlockOperation:
        """Positional block operation: evaluates the model where the block lies."""
        amplitudes = self.model.amplitudes()
        floor = 1e-3 * np.maximum(0.5 * np.sum(amplitudes**2, axis=1), 1e-12)
        spread = amplitudes.sum(axis=1)  # largest possible noise excursion per band
        sigma = self.fill_sigma if self.restores_clipping else 0.0

        def func(data: np.ndarray, window: Window) -> np.ndarray:
            eta = self.model.pattern(window)
            g3 = data if data.ndim == 3 else data[:, :, None]
            e3 = eta if eta.ndim == 3 else np.repeat(eta[:, :, None], g3.shape[2], axis=2)
            out = np.empty(g3.shape)
            for b in range(g3.shape[2]):
                m = min(b, len(floor) - 1)
                out[:, :, b] = _remove_band(
                    g3[:, :, b], e3[:, :, b], self.window, floor[m], self.clip, sigma, spread[m]
                )
            return out if data.ndim == 3 else out[:, :, 0]

        return BlockOperation(
            func=func,
            halo=self.reach(),
            name=f"interference_removal_{len(self.centers)}",
            # Per band: output and model (8 + 8). Single-band working set: complex pattern
            # (16), product images and box means (6 x 8), clipping masks, blend and the two
            # Gaussian sums of the fill (5 x 8), plus temporaries: 120 bytes per pixel keeps
            # the estimate above the tracemalloc measurement (tests/frequency).
            memory=MemoryModel(per_band=16.0, work=120.0, extra=0.0, pad=0, margin=1.25),
            positional=True,
        )

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Remove the interference from an in-memory image."""
        data = np.asarray(image, dtype=np.float64)
        return self.operation().run(data, (0, 0, data.shape[0], data.shape[1]))


def fill_sigma_for(frequencies: Sequence[Frequency]) -> float:
    """Fill width for clipped pixels: 0.4 of the longest period, between 4 and 30 px.

    Clipped bands are about half a period wide; the fill must reach across them from the
    unclipped pixels on either side.
    """
    longest = max(1.0 / float(np.hypot(fu, fv)) for fu, fv in frequencies)
    return float(np.clip(0.4 * longest, 4.0, 30.0))


def remove_interference(
    image: np.ndarray | BlockSource,
    peaks: Sequence[PeriodicPeak],
    *,
    radius: float,
    window: int | None = None,
    restore_clipped: bool = True,
    nodata: float | None = None,
    workers: int = 1,
) -> InterferenceRemoval:
    """Fit the interference at ``peaks`` and return the removal (not yet applied).

    Primary peaks (``origin`` a single letter) are refined to the periodogram maximum; harmonics
    and mixing products are placed exactly at the same integer combinations of the refined
    primaries, as distortion produces them. With ``restore_clipped`` the input's clipping is
    detected and clipped pixels are restored from their neighbours.
    """
    peaks = list(peaks)
    if not peaks:
        raise ValueError("No peaks given: there is no interference to remove.")
    primaries = [p for p in peaks if len(p.origin) == 1 and p.origin.isalpha()]
    refined = dict(
        zip(
            [p.origin for p in primaries],
            refine_frequencies(
                image, [(p.fu, p.fv) for p in primaries], nodata=nodata, workers=workers
            ),
            strict=True,
        )
    )
    frequencies = [
        refined[p.origin] if p.origin in refined else _combination_frequency(p, refined)
        for p in peaks
    ]
    window = window or optimum_window(frequencies)
    clip = (
        detect_clipping(image, nodata=nodata, workers=workers) if restore_clipped else ClipLevels()
    )
    model = fit_sinusoids(
        image, frequencies, clip=clip, clip_window=window, nodata=nodata, workers=workers
    )
    notch = NotchFilter(tuple(frequencies), radius=radius)
    sigma = fill_sigma_for(frequencies) if restore_clipped else 0.0
    return InterferenceRemoval(notch, model, window, clip, sigma)


def _combination_frequency(peak: PeriodicPeak, primaries: dict[str, Frequency]) -> Frequency:
    """Exact position of a product such as ``"2A - B"`` from the refined primaries."""
    terms = peak.origin.replace(" - ", " + -").split(" + ")
    fu = fv = 0.0
    for term in terms:
        term = term.strip()
        sign = -1.0 if term.startswith("-") else 1.0
        term = term.lstrip("-")
        letter = term[-1]
        k = float(term[:-1]) if term[:-1] else 1.0
        if letter not in primaries:
            return (peak.fu, peak.fv)
        fu += sign * k * primaries[letter][0]
        fv += sign * k * primaries[letter][1]
    if fu < 0 or (fu == 0 and fv < 0):
        fu, fv = -fu, -fv
    return (fu, fv)
