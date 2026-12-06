"""Streaming statistics for the first pass of two-pass (global) operations.

Global operations such as histogram equalization, percentile stretching and PCA need statistics
of the *whole* image. These accumulators are updated block by block and are tiny compared to the
image: a 16-bit histogram is 65536 counters, a band covariance matrix is ``B x B`` numbers. The
result is exact, not an approximation from a sample.

* :class:`HistogramAccumulator`: per-band histograms over fixed bins. For integer data with one
  bin per value (``bins = 65536`` over ``[0, 65536)`` for uint16) percentiles are exact.
* :class:`MomentsAccumulator`: per-band count, mean, covariance, minimum and maximum, merged with
  the pairwise (Chan et al.) update, which is numerically stable for billions of pixels.
"""

from __future__ import annotations

import numpy as np

__all__ = ["HistogramAccumulator", "MomentsAccumulator"]


def _as_pixels(data: np.ndarray, nodata: float | None) -> np.ndarray:
    """Flatten ``(h, w)`` or ``(h, w, b)`` to ``(n, b)`` valid pixels."""
    pixels = data.reshape(-1, 1) if data.ndim == 2 else data.reshape(-1, data.shape[2])
    if nodata is not None:
        pixels = pixels[~np.all(pixels == nodata, axis=1)]
    return pixels.astype(np.float64, copy=False)


class HistogramAccumulator:
    """Per-band histograms accumulated over blocks.

    Parameters
    ----------
    n_bands : int
        Number of bands.
    value_range : tuple of float
        ``[low, high)`` covered by the bins; values outside are counted in the end bins.
    bins : int
        Number of equal-width bins.
    nodata : float, optional
        Pixels whose bands all equal ``nodata`` are ignored.
    """

    def __init__(
        self,
        n_bands: int,
        value_range: tuple[float, float] = (0.0, 65536.0),
        bins: int = 65536,
        nodata: float | None = None,
    ) -> None:
        low, high = (float(v) for v in value_range)
        if not high > low:
            raise ValueError(f"value_range must satisfy low < high; got {value_range}.")
        self.n_bands = int(n_bands)
        self.low, self.high, self.bins = low, high, int(bins)
        self.nodata = nodata
        self.counts = np.zeros((self.n_bands, self.bins), dtype=np.int64)

    @property
    def edges(self) -> np.ndarray:
        """Bin edges, ``bins + 1`` values."""
        return np.linspace(self.low, self.high, self.bins + 1)

    @property
    def total(self) -> np.ndarray:
        """Number of counted pixels per band."""
        return self.counts.sum(axis=1)

    def update(self, data: np.ndarray) -> None:
        """Add the valid pixels of one block."""
        pixels = _as_pixels(data, self.nodata)
        if pixels.shape[1] != self.n_bands:
            raise ValueError(f"Expected {self.n_bands} band(s), got {pixels.shape[1]}.")
        scale = self.bins / (self.high - self.low)
        index = np.clip(((pixels - self.low) * scale).astype(np.int64), 0, self.bins - 1)
        for band in range(self.n_bands):
            self.counts[band] += np.bincount(index[:, band], minlength=self.bins)

    def merge(self, other: HistogramAccumulator) -> None:
        """Add another accumulator with identical binning (for parallel reductions)."""
        if (other.low, other.high, other.bins, other.n_bands) != (
            self.low,
            self.high,
            self.bins,
            self.n_bands,
        ):
            raise ValueError("Histograms must share range, bins and band count to be merged.")
        self.counts += other.counts

    def cdf(self) -> np.ndarray:
        """Cumulative distribution per band, ``(n_bands, bins)``, ending at 1."""
        totals = np.maximum(self.total, 1)[:, None]
        return np.cumsum(self.counts, axis=1) / totals

    def percentiles(self, q: float | list[float]) -> np.ndarray:
        """Percentiles per band, ``(n_bands, len(q))``, as the lower edge of the bin reached.

        With one bin per integer value this equals ``numpy.percentile(..., method="lower")``
        on the full image.
        """
        q = np.atleast_1d(np.asarray(q, dtype=np.float64))
        if np.any((q < 0) | (q > 100)):
            raise ValueError("Percentiles must lie in [0, 100].")
        out = np.empty((self.n_bands, q.size))
        edges = self.edges
        for band in range(self.n_bands):
            total = self.total[band]
            if total == 0:
                out[band] = np.nan
                continue
            # Rank (0-based) of the requested order statistic, as numpy's "lower" method.
            ranks = np.floor(q / 100.0 * (total - 1)).astype(np.int64)
            cumulative = np.cumsum(self.counts[band])
            out[band] = edges[np.searchsorted(cumulative, ranks, side="right")]
        return out


class MomentsAccumulator:
    """Per-band count, mean, covariance, minimum and maximum accumulated over blocks.

    Parameters
    ----------
    n_bands : int
        Number of bands.
    nodata : float, optional
        Pixels whose bands all equal ``nodata`` are ignored.
    """

    def __init__(self, n_bands: int, nodata: float | None = None) -> None:
        self.n_bands = int(n_bands)
        self.nodata = nodata
        self.count = 0
        self.mean = np.zeros(self.n_bands)
        self._m2 = np.zeros((self.n_bands, self.n_bands))  # sum of centred outer products
        self.minimum = np.full(self.n_bands, np.inf)
        self.maximum = np.full(self.n_bands, -np.inf)

    def update(self, data: np.ndarray) -> None:
        """Add the valid pixels of one block."""
        pixels = _as_pixels(data, self.nodata)
        if pixels.shape[1] != self.n_bands:
            raise ValueError(f"Expected {self.n_bands} band(s), got {pixels.shape[1]}.")
        if pixels.shape[0] == 0:
            return
        mean = pixels.mean(axis=0)
        centred = pixels - mean
        self._combine(pixels.shape[0], mean, centred.T @ centred)
        self.minimum = np.minimum(self.minimum, pixels.min(axis=0))
        self.maximum = np.maximum(self.maximum, pixels.max(axis=0))

    def merge(self, other: MomentsAccumulator) -> None:
        """Combine with another accumulator over the same bands."""
        if other.n_bands != self.n_bands:
            raise ValueError("Accumulators must have the same band count to be merged.")
        if other.count:
            self._combine(other.count, other.mean, other._m2)
            self.minimum = np.minimum(self.minimum, other.minimum)
            self.maximum = np.maximum(self.maximum, other.maximum)

    @property
    def covariance(self) -> np.ndarray:
        """Population covariance matrix ``(n_bands, n_bands)`` (divides by N)."""
        if self.count == 0:
            return np.full((self.n_bands, self.n_bands), np.nan)
        return self._m2 / self.count

    @property
    def std(self) -> np.ndarray:
        """Population standard deviation per band."""
        return np.sqrt(np.diag(self.covariance))

    def _combine(self, n_b: int, mean_b: np.ndarray, m2_b: np.ndarray) -> None:
        """Chan et al. pairwise update of count, mean and centred second moments."""
        n_a = self.count
        n = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / n)
        self._m2 = self._m2 + m2_b + np.outer(delta, delta) * (n_a * n_b / n)
        self.count = n
