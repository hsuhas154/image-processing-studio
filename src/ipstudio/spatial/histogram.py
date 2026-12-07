r"""Histograms and global histogram equalization.

Equalization maps each value through the cumulative distribution of the image,

.. math::

    s = T(r) = \int_{-\infty}^{r} p(w)\, dw = \mathrm{CDF}(r),

so the output is (as nearly as discrete data allow) uniformly distributed on ``[0, 1]``: every
part of the range is used, and the most frequent values are spread the most. The textbook
discrete form ``s_k = (L - 1) \sum_{j \le k} p_j`` gives a step at every bin; here the CDF is
evaluated at the bin edges and interpolated linearly in between, which treats values as
uniformly spread inside each bin. For integer data with one bin per value the two agree at the
data values; for floating-point data (for example a filter output) the result is smooth rather
than quantized to the bin count.

The histogram comes from :class:`~ipstudio.core.statistics.HistogramAccumulator`, so the same
mapping can be built in one pass over a raster of any size and then applied block by block.

Equalization is a visual-branch operation: it changes pixel values non-linearly and is only
for display products, never for data that is measured afterwards.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ipstudio.core.statistics import HistogramAccumulator
from ipstudio.core.validation import as_float_image

__all__ = [
    "DEFAULT_FLOAT_BINS",
    "EqualizationMap",
    "array_feed",
    "build_equalization",
    "equalization_map",
    "equalize",
    "histogram_bins",
]

DEFAULT_FLOAT_BINS = 4096

#: Calls its argument with every block of an image (one pass over the data).
Feed = Callable[[Callable[[np.ndarray], None]], object]


@dataclass(frozen=True)
class EqualizationMap:
    """Monotonic mapping of data values to ``[0, 1]`` through a cumulative distribution.

    Attributes
    ----------
    edges : np.ndarray
        Bin edges, ``bins + 1`` increasing values.
    levels : np.ndarray
        CDF at each edge: 0 at the first edge, 1 at the last.
    """

    edges: np.ndarray
    levels: np.ndarray

    def apply(self, data: np.ndarray) -> np.ndarray:
        """Map values (any shape; one mapping for every band) to ``[0, 1]``."""
        return np.interp(as_float_image(data), self.edges, self.levels)


def equalization_map(histogram: HistogramAccumulator) -> EqualizationMap:
    """Build the equalization mapping from an accumulated histogram, pooling all bands.

    Applying one monotonic mapping to every band keeps the order of the bands at each pixel,
    so colours keep their hue order; equalizing each band separately would shift the colour
    balance.
    """
    counts = histogram.counts.sum(axis=0)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("The histogram is empty; nothing to equalize.")
    levels = np.concatenate([[0.0], np.cumsum(counts) / total])
    return EqualizationMap(edges=histogram.edges, levels=levels)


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


class _ValueRange:
    """Minimum and maximum over all bands of the valid pixels seen so far."""

    def __init__(self, nodata: float | None) -> None:
        self.nodata = nodata
        self.low, self.high = np.inf, -np.inf

    def update(self, block: np.ndarray) -> None:
        pixels = block.reshape(-1, 1 if block.ndim == 2 else block.shape[2])
        if self.nodata is not None:
            pixels = pixels[~np.all(pixels == self.nodata, axis=1)]
        if pixels.size:
            self.low = min(self.low, float(pixels.min()))
            self.high = max(self.high, float(pixels.max()))


def build_equalization(
    feed: Feed,
    n_bands: int,
    dtype: np.dtype,
    *,
    nodata: float | None = None,
    bins: int = DEFAULT_FLOAT_BINS,
) -> EqualizationMap:
    """Equalization mapping of a whole image in two passes: value range, then histogram.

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
    bounds = _ValueRange(nodata)
    feed(bounds.update)
    if bounds.low > bounds.high:
        raise ValueError("The image has no valid pixels; nothing to equalize.")
    value_span, count = histogram_bins(bounds.low, bounds.high, np.dtype(dtype), bins)
    histogram = HistogramAccumulator(n_bands, value_span, count, nodata=nodata)
    feed(histogram.update)
    return equalization_map(histogram)


def array_feed(data: np.ndarray, rows: int = 1024) -> Feed:
    """Feed an in-memory array in strips of ``rows`` rows (bounds the temporary copies)."""
    return lambda update: [update(data[r : r + rows]) for r in range(0, data.shape[0], rows)]


def equalize(
    image: np.ndarray, *, nodata: float | None = None, bins: int = DEFAULT_FLOAT_BINS
) -> np.ndarray:
    """Equalize an in-memory image with one joint mapping; returns ``[0, 1]`` floats."""
    data = np.asarray(image)
    n_bands = 1 if data.ndim == 2 else data.shape[2]
    mapping = build_equalization(array_feed(data), n_bands, data.dtype, nodata=nodata, bins=bins)
    return mapping.apply(data)
