r"""Histograms, global histogram equalization and histogram matching.

**Equalization** maps each value through the cumulative distribution of the image,

.. math::

    s = T(r) = \int_{-\infty}^{r} p(w)\, dw = \mathrm{CDF}(r),

so the output is (as nearly as discrete data allow) uniformly distributed on ``[0, 1]``: every
part of the range is used, and the most frequent values are spread the most. The textbook
discrete form ``s_k = (L - 1) \sum_{j \le k} p_j`` gives a step at every bin; here the CDF is
evaluated at the bin edges and interpolated linearly in between, which treats values as
uniformly spread inside each bin. For integer data with one bin per value the two agree at the
data values; for floating-point data (for example a filter output) the result is smooth rather
than quantized to the bin count.

**Matching** maps the source's distribution onto a reference's: a value at cumulative
probability ``u`` in the source becomes the reference value at the same probability,

.. math::

    g(r) = F_{ref}^{-1}\big(F_{src}(r)\big).

It is how pan-sharpening makes a PAN band statistically comparable with an MS band before
injecting its detail. **Robust matching** (ported from the C++ fusion code) ignores the
extreme tails: the C++ version clips both images to their 0.5 and 99.5 percentiles and then
matches. That is the same as clamping ``u`` to ``[0.005, 0.995]``, which is how it is done here:
the central quantiles are matched exactly and the few outliers (specular roofs, saturated
pixels) cannot stretch the mapping.

Every mapping here is an :class:`IntensityMap`, a monotonic piecewise-linear function. The
histograms come from :class:`~ipstudio.core.statistics.HistogramAccumulator`, so a mapping is
built in two passes over a raster of any size and then applied block by block.

Equalization is a visual-branch operation (display products only). Matching is used in the
radiometric branch, but only to bring one band onto another's scale before a modelled
operation, never as a final enhancement.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ipstudio.core.statistics import HistogramAccumulator
from ipstudio.core.validation import as_float_image

__all__ = [
    "DEFAULT_FLOAT_BINS",
    "IntensityMap",
    "ValueRange",
    "array_feed",
    "build_equalization",
    "build_histogram",
    "equalization_map",
    "equalize",
    "histogram_bins",
    "match_histograms",
    "matching_map",
]

DEFAULT_FLOAT_BINS = 4096

#: Calls its argument with every block of an image (one pass over the data).
Feed = Callable[[Callable[[np.ndarray], None]], object]


@dataclass(frozen=True)
class IntensityMap:
    """Monotonic piecewise-linear mapping of data values.

    Attributes
    ----------
    inputs : np.ndarray
        Increasing knot positions (input values).
    outputs : np.ndarray
        Output value at each knot. Inputs beyond the first or last knot take the end outputs.
    """

    inputs: np.ndarray
    outputs: np.ndarray

    def apply(self, data: np.ndarray) -> np.ndarray:
        """Map values (any shape; the same mapping for every band)."""
        return np.interp(as_float_image(data), self.inputs, self.outputs)


def _cdf_at_edges(counts: np.ndarray) -> np.ndarray:
    """Cumulative distribution at the ``bins + 1`` edges: fraction of pixels below each edge."""
    total = int(counts.sum())
    if total == 0:
        raise ValueError("The histogram is empty.")
    return np.concatenate([[0.0], np.cumsum(counts) / total])


def equalization_map(histogram: HistogramAccumulator) -> IntensityMap:
    """Build the equalization mapping from an accumulated histogram, pooling all bands.

    Applying one monotonic mapping to every band keeps the order of the bands at each pixel,
    so colours keep their hue order; equalizing each band separately would shift the colour
    balance.
    """
    return IntensityMap(histogram.edges, _cdf_at_edges(histogram.counts.sum(axis=0)))


def matching_map(
    source: HistogramAccumulator,
    reference: HistogramAccumulator,
    *,
    source_band: int = 0,
    reference_band: int = 0,
    tails: float = 0.0,
) -> IntensityMap:
    """Histogram-matching mapping ``F_ref^-1(F_src(r))`` from two accumulated histograms.

    For rasters too large to sort (the mapping is built in streaming passes). Each occupied
    source bin is represented by its middle of mass: the quantile halfway through its pixels,
    taken at the bin's level (integer data, one bin per level) or centre (floating point).
    That quantile is located inside the reference's occupied bins: exactly at a level for
    integer data, linearly within the bin otherwise. Matching an integer image to itself is
    exact; floating-point data is exact at bin centres.

    Parameters
    ----------
    source, reference : HistogramAccumulator
        Histograms of the image to transform and of the image whose distribution it takes.
    source_band, reference_band : int
        Bands of each histogram to use.
    tails : float
        Percent ignored at each end (robust matching): quantiles are clamped to
        ``[tails, 100 - tails]`` percent. 0 matches the full distributions.
    """
    _check_tails(tails)
    counts = source.counts[source_band]
    occupied = counts > 0
    if not occupied.any():
        raise ValueError("The source histogram is empty.")
    cdf = _cdf_at_edges(counts)
    middle = (0.5 * (cdf[:-1] + cdf[1:]))[occupied]
    edges = source.edges
    knots = edges[:-1] if _unit_bins(source) else 0.5 * (edges[:-1] + edges[1:])
    quantiles = np.clip(middle, tails / 100.0, 1.0 - tails / 100.0)
    return IntensityMap(knots[occupied], _inverse_cdf(reference, reference_band, quantiles))


def _unit_bins(histogram: HistogramAccumulator) -> bool:
    """Whether the histogram has one bin per integer level (built for integer data)."""
    return (
        histogram.bins == round(histogram.high - histogram.low)
        and float(histogram.low).is_integer()
    )


def _inverse_cdf(histogram: HistogramAccumulator, band: int, quantiles: np.ndarray) -> np.ndarray:
    """Values at the given quantiles, located inside the occupied bins of a histogram."""
    counts = histogram.counts[band]
    cdf = _cdf_at_edges(counts)
    occupied = counts > 0
    lower, upper = cdf[:-1][occupied], cdf[1:][occupied]
    start = histogram.edges[:-1][occupied]
    width = np.diff(histogram.edges)[occupied]
    index = np.clip(np.searchsorted(upper, quantiles, side="left"), 0, upper.size - 1)
    if _unit_bins(histogram):
        return start[index]  # integer levels: the level holding that quantile
    fraction = np.clip((quantiles - lower[index]) / (upper[index] - lower[index]), 0.0, 1.0)
    return start[index] + fraction * width[index]


def _check_tails(tails: float) -> None:
    if not 0.0 <= tails < 50.0:
        raise ValueError(f"tails must lie in [0, 50) percent; got {tails}.")


def histogram_bins(
    low: float, high: float, dtype: np.dtype, bins: int = DEFAULT_FLOAT_BINS
) -> tuple[tuple[float, float], int]:
    """Range and bin count for a histogram of data in ``[low, high]``.

    Integer data gets one bin per value (exact); floating-point data gets ``bins`` equal bins.
    The upper end is nudged past ``high`` so the maximum falls inside the last bin.
    """
    if np.issubdtype(dtype, np.integer):
        start, stop = int(np.floor(low)), int(np.floor(high)) + 1
        return (float(start), float(stop)), stop - start
    if not high > low:
        high = low + 1.0
    return (low, high + (high - low) * 1e-9), int(bins)


class ValueRange:
    """Minimum and maximum over all bands of the valid pixels seen so far."""

    def __init__(self, nodata: float | None) -> None:
        self.nodata = nodata
        self.low, self.high = np.inf, -np.inf

    def update(self, block: np.ndarray) -> None:
        """Widen the range to include the valid pixels of ``block``."""
        pixels = block.reshape(-1, 1 if block.ndim == 2 else block.shape[2])
        if self.nodata is not None:
            pixels = pixels[~np.all(pixels == self.nodata, axis=1)]
        if pixels.size:
            self.low = min(self.low, float(pixels.min()))
            self.high = max(self.high, float(pixels.max()))


def build_histogram(
    feed: Feed,
    n_bands: int,
    dtype: np.dtype,
    *,
    nodata: float | None = None,
    bins: int = DEFAULT_FLOAT_BINS,
) -> HistogramAccumulator:
    """Histogram of a whole image in two passes: value range, then counts.

    Parameters
    ----------
    feed : callable
        Calls its argument with every block of the image; for example
        ``lambda update: reduce_raster(source, update)`` for a raster on disk, or
        :func:`array_feed` for an array in memory.
    n_bands : int
        Number of bands per block.
    dtype : numpy dtype
        Data type of the image (integer data gets one exact bin per value).
    nodata : float, optional
        Pixels whose bands all equal ``nodata`` are ignored.
    bins : int
        Number of bins for floating-point data.
    """
    bounds = ValueRange(nodata)
    feed(bounds.update)
    if bounds.low > bounds.high:
        raise ValueError("The image has no valid pixels.")
    value_span, count = histogram_bins(bounds.low, bounds.high, np.dtype(dtype), bins)
    histogram = HistogramAccumulator(n_bands, value_span, count, nodata=nodata)
    feed(histogram.update)
    return histogram


def build_equalization(
    feed: Feed,
    n_bands: int,
    dtype: np.dtype,
    *,
    nodata: float | None = None,
    bins: int = DEFAULT_FLOAT_BINS,
) -> IntensityMap:
    """Equalization mapping of a whole image (see :func:`build_histogram` for the arguments)."""
    return equalization_map(build_histogram(feed, n_bands, dtype, nodata=nodata, bins=bins))


def array_feed(data: np.ndarray, rows: int = 1024) -> Feed:
    """Feed an in-memory array in strips of ``rows`` rows (bounds the temporary copies)."""
    return lambda update: [update(data[r : r + rows]) for r in range(0, data.shape[0], rows)]


def _bands(data: np.ndarray) -> int:
    return 1 if data.ndim == 2 else data.shape[2]


def equalize(
    image: np.ndarray, *, nodata: float | None = None, bins: int = DEFAULT_FLOAT_BINS
) -> np.ndarray:
    """Equalize an in-memory image with one joint mapping; returns ``[0, 1]`` floats."""
    data = np.asarray(image)
    mapping = build_equalization(
        array_feed(data), _bands(data), data.dtype, nodata=nodata, bins=bins
    )
    return mapping.apply(data)


def match_histograms(
    source: np.ndarray,
    reference: np.ndarray,
    *,
    tails: float = 0.0,
    nodata: float | None = None,
) -> np.ndarray:
    """Give ``source`` the value distribution of ``reference``: exact quantile mapping.

    Each source pixel's rank fraction ``u = rank / (n - 1)`` (tied values share their average
    rank) is looked up in the sorted reference with linear interpolation. No binning is
    involved, so matching an image to itself returns it unchanged and the output quantiles
    equal the reference's. The images may differ in size (a PAN band matched to a smaller MS
    band); with several bands each source band is matched to the reference band of the same
    index. ``tails`` (percent) gives robust matching: ``u`` is clamped to
    ``[tails, 100 - tails]`` percent, the same as clipping both images at those percentiles
    first. The C++ fusion code used 0.5. Pixels equal to ``nodata`` (in every band) are left
    unchanged and ignored. For rasters too large to sort, use :func:`matching_map`.
    """
    from scipy.stats import rankdata

    _check_tails(tails)
    src, ref = np.asarray(source), np.asarray(reference)
    if _bands(src) != _bands(ref):
        raise ValueError(f"Band counts differ: {_bands(src)} and {_bands(ref)}.")
    src3 = src if src.ndim == 3 else src[:, :, None]
    ref3 = ref if ref.ndim == 3 else ref[:, :, None]
    src_valid = _valid_pixels(src3, nodata)
    ref_valid = _valid_pixels(ref3, nodata)
    if not src_valid.any() or not ref_valid.any():
        raise ValueError("Source or reference has no valid pixels.")
    out = src3.astype(np.float64)
    for b in range(src3.shape[2]):
        values = src3[:, :, b][src_valid]
        targets = np.sort(ref3[:, :, b][ref_valid].astype(np.float64))
        ranks = rankdata(values, method="average") - 1.0
        # Position in the sorted reference: rank scaled to its length. Computed directly (not
        # through a fraction) so equal sizes give exact integer positions.
        positions = ranks * (targets.size - 1) / max(values.size - 1, 1)
        bounds = (targets.size - 1) * np.array([tails / 100.0, 1.0 - tails / 100.0])
        positions = np.clip(positions, *bounds)
        below = np.floor(positions).astype(np.int64)
        above = np.minimum(below + 1, targets.size - 1)
        fraction = positions - below
        out[:, :, b][src_valid] = targets[below] + fraction * (targets[above] - targets[below])
    return out if src.ndim == 3 else out[:, :, 0]


def _valid_pixels(data: np.ndarray, nodata: float | None) -> np.ndarray:
    """Mask of pixels not equal to ``nodata`` in every band (``data`` is ``(h, w, b)``)."""
    if nodata is None:
        return np.ones(data.shape[:2], dtype=bool)
    return ~np.all(data == nodata, axis=2)
