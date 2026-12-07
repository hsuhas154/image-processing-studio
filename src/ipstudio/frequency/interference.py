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

The mean brightness is kept: the model's constant term is fitted but not subtracted, and the
weights are bounded.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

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
    "InterferenceRemoval",
    "SinusoidModel",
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
    nodata: float | None = None,
    workers: int = 1,
) -> SinusoidModel:
    """Least-squares fit of sinusoids at fixed frequencies, per band, in one streaming pass.

    The design matrix ``D`` holds a constant and the cos and sin of every frequency; the
    normal equations ``D^T D c = D^T g`` are accumulated block by block, so memory does not
    grow with the image. The constant absorbs the mean and is not part of the model.
    """
    if not frequencies:
        raise ValueError("At least one frequency is needed.")
    source = _as_source(image)
    k = len(frequencies)
    gram = np.zeros((2 * k + 1, 2 * k + 1))
    moments: np.ndarray | None = None

    def consume(window: Window, data: np.ndarray) -> None:
        nonlocal moments
        keep = _valid(data, nodata)
        design = np.empty((keep.sum(), 2 * k + 1))
        design[:, :-1] = _basis(frequencies, window)[keep]
        design[:, -1] = 1.0
        values = data.reshape(data.shape[0] * data.shape[1], -1)[keep]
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


def _optimum_subtract(
    data: np.ndarray, eta: np.ndarray, size: int, floor: np.ndarray
) -> np.ndarray:
    """``g - w eta`` per band with the locally optimal weight ``w`` (``size x size`` means)."""
    g3 = data if data.ndim == 3 else data[:, :, None]
    e3 = eta if eta.ndim == 3 else eta[:, :, None]
    out = np.empty(g3.shape)
    for b in range(g3.shape[2]):
        g, e = g3[:, :, b], e3[:, :, b]
        mean_g = uniform_filter(g, size, mode="reflect")
        mean_e = uniform_filter(e, size, mode="reflect")
        cov = uniform_filter(g * e, size, mode="reflect") - mean_g * mean_e
        var = uniform_filter(e * e, size, mode="reflect") - mean_e * mean_e
        weight = np.where(
            var > floor[b], np.clip(cov / np.maximum(var, 1e-300), 0.0, MAX_WEIGHT), 0.0
        )
        out[:, :, b] = g - weight * e
    return out if data.ndim == 3 else out[:, :, 0]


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
    """

    notch: NotchFilter
    model: SinusoidModel
    window: int

    @property
    def centers(self) -> tuple[Frequency, ...]:
        """Noise frequencies (one per symmetric pair)."""
        return self.model.frequencies

    def transfer(self, shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        """Notch transfer at the noise frequencies (for display)."""
        return self.notch.transfer(shape, half=half)

    def reach(self, tolerance: float = 1e-3) -> int:
        """Halo of the optimum weights: half the window."""
        return self.window // 2

    def operation(self) -> BlockOperation:
        """Positional block operation: evaluates the model where the block lies."""
        power = 0.5 * np.sum(self.model.amplitudes() ** 2, axis=1)
        floor = 1e-3 * np.maximum(power, 1e-12)  # no weight where the model is ~zero

        def func(data: np.ndarray, window: Window) -> np.ndarray:
            eta = self.model.pattern(window)
            if data.ndim == 3 and eta.ndim == 2:
                eta = np.repeat(eta[:, :, None], data.shape[2], axis=2)
            return _optimum_subtract(data, eta, self.window, floor)

        return BlockOperation(
            func=func,
            halo=self.window // 2,
            name=f"interference_removal_{len(self.centers)}",
            # Per band: output and model (8 + 8). Single-band working set: complex pattern
            # (16), product images and four box means (6 x 8).
            memory=MemoryModel(per_band=16.0, work=64.0, extra=0.0, pad=0, margin=1.25),
            positional=True,
        )

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Remove the interference from an in-memory image."""
        data = np.asarray(image, dtype=np.float64)
        return self.operation().run(data, (0, 0, data.shape[0], data.shape[1]))


def remove_interference(
    image: np.ndarray | BlockSource,
    peaks: Sequence[PeriodicPeak],
    *,
    radius: float,
    window: int | None = None,
    nodata: float | None = None,
    workers: int = 1,
) -> InterferenceRemoval:
    """Fit the interference at ``peaks`` and return the removal (not yet applied).

    Primary peaks (``origin`` a single letter) are refined to the periodogram maximum; harmonics
    and mixing products are placed exactly at the same integer combinations of the refined
    primaries, as distortion produces them.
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
    model = fit_sinusoids(image, frequencies, nodata=nodata, workers=workers)
    notch = NotchFilter(tuple(frequencies), radius=radius)
    return InterferenceRemoval(notch, model, window or optimum_window(frequencies))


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
