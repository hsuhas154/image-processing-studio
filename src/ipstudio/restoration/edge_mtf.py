r"""Measure a sensor's MTF from straight edges in its own imagery (slanted-edge method).

A single image samples the blur of an edge only once per pixel, too coarse to see a PSF a pixel
wide. An edge slightly tilted against the pixel grid, however, crosses every row at a different
sub-pixel position. Projecting all pixels of a window onto the distance from the fitted edge
line therefore samples the edge spread function (ESF) at many sub-pixel offsets, binned here
at a tenth of a pixel (ISO 12233 uses a quarter, which at some tilts leaves the sub-pixel
phases bunched within bins and biases the result by up to 0.05; a tenth does not). Then

.. math:: \mathrm{LSF}(d) = \frac{d\,\mathrm{ESF}}{dd}, \qquad
          \mathrm{MTF}(f) = |\mathcal{F}\{\mathrm{LSF}\}(f)| \,/\, |\mathcal{F}\{\mathrm{LSF}\}(0)|.

Two known smoothings of the measurement itself are divided out: the central difference used
for the derivative (``sin(2 pi f D) / (2 pi f D)``) and the averaging of samples into bins of
width ``D`` (``sinc(f D)``).

:func:`edge_mtf` measures one window holding one edge. :func:`find_edges` scans an image for
windows that qualify: one straight, high-contrast edge between two uniform areas, tilted
between 2 and 40 degrees from the rows or columns (the tilt provides the sub-pixel phases).
:func:`measure_mtf` combines both and reports the median over the edges found.

Limits. The method assumes an ideal step: two uniform areas meeting along a straight line.
Calibration teams use dedicated targets for that reason. Natural edges (field borders with a
road, hedge or ditch along them, roofs with eaves) are softer than the sensor and read low: on
the Sentinel-2B La Crau scene, 60 of the strongest natural edges in a 41 km square give a median
of 0.10 against the published in-flight 0.27. On synthetic edges of known blur it is exact to
about 0.01 (0.03 at a contrast-to-noise ratio of 40).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["EdgeMeasurement", "MtfEstimate", "edge_mtf", "find_edges", "measure_mtf"]

#: ESF bin width in pixels (ten times oversampling).
BIN = 0.1
#: Half-width (pixels) of the neighbourhood of the steepest step used to locate the edge per row.
EDGE_HALF_WIDTH = 4


@dataclass(frozen=True)
class EdgeMeasurement:
    """MTF measured on one edge window."""

    frequencies: np.ndarray  # cycles per pixel, along the edge normal
    mtf: np.ndarray
    angle: float  # degrees from the nearest image axis
    contrast_to_noise: float
    window: tuple[int, int, int]  # (row, col, size)

    def at(self, frequency: float) -> float:
        """MTF at ``frequency`` cycles per pixel (linear interpolation)."""
        return float(np.interp(frequency, self.frequencies, self.mtf))


@dataclass(frozen=True)
class MtfEstimate:
    """MTF at Nyquist combined over several edges."""

    nyquist: float  # median over the edges
    spread: float  # half the interquartile range
    edges: list[EdgeMeasurement]


def _edge_line(window: np.ndarray) -> tuple[float, float, float]:
    """Fit ``x = a + b y`` to a near-vertical edge; return ``(a, b, rms residual)``.

    Each row's edge position is the centroid of its rising differences within a few pixels of
    the steepest one: summing over the whole row would let noise pull every centroid towards
    the middle and flatten the fitted slope.
    """
    derivative = np.diff(window, axis=1)
    if derivative.sum() < 0:
        derivative = -derivative  # rising edge
    columns = np.arange(window.shape[1] - 1) + 0.5
    peak = np.argmax(derivative, axis=1)[:, None]
    near = np.abs(np.arange(derivative.shape[1])[None, :] - peak) <= EDGE_HALF_WIDTH
    weights = np.where(near, np.clip(derivative, 0.0, None), 0.0)
    total = weights.sum(axis=1)
    if np.any(total == 0):
        return 0.0, 0.0, np.inf
    centroids = (weights * columns).sum(axis=1) / total
    rows = np.arange(window.shape[0])
    b, a = np.polyfit(rows, centroids, 1)
    residual = centroids - (a + b * rows)
    return float(a), float(b), float(np.sqrt(np.mean(residual**2)))


def _oriented(window: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return the window turned so the edge runs along the rows (near-vertical)."""
    gy, gx = np.gradient(window)
    vertical = np.abs(gx).sum() >= np.abs(gy).sum()
    return (window, False) if vertical else (window.T, True)


def edge_mtf(window: np.ndarray, *, origin: tuple[int, int] = (0, 0)) -> EdgeMeasurement:
    """Measure the MTF across the single straight edge in ``window`` (square, one band)."""
    data, _ = _oriented(np.asarray(window, dtype=np.float64))
    size = data.shape[0]
    a, b, _ = _edge_line(data)
    rows, cols = np.mgrid[0:size, 0:size]
    # Signed distance of every pixel centre from the edge line, perpendicular to it.
    distance = ((cols - (a + b * rows)) / np.sqrt(1.0 + b * b)).ravel()
    values = data.ravel()
    reach = size / 2 - 1
    keep = np.abs(distance) <= reach
    edges = np.arange(-reach, reach + BIN, BIN)
    index = np.digitize(distance[keep], edges) - 1
    count = np.bincount(index, minlength=len(edges) - 1)[: len(edges) - 1]
    total = np.bincount(index, weights=values[keep], minlength=len(edges) - 1)[: len(edges) - 1]
    centres = (edges[:-1] + edges[1:]) / 2
    filled = count > 0
    esf = np.interp(centres, centres[filled], total[filled] / count[filled])
    if esf[-1] < esf[0]:
        esf = esf[::-1]  # dark to bright, so the LSF is positive
    lsf = np.gradient(esf, BIN)  # central difference
    peak = int(np.argmax(lsf))
    n = len(lsf)
    offset = np.arange(n) - peak
    hamming = 0.54 + 0.46 * np.cos(np.pi * offset / max(peak, n - 1 - peak))
    spectrum = np.abs(np.fft.rfft(lsf * np.clip(hamming, 0.0, None)))
    frequencies = np.fft.rfftfreq(n, d=BIN)
    phase = 2 * np.pi * frequencies * BIN
    derivative_response = np.where(phase > 0, np.sin(phase) / np.where(phase > 0, phase, 1), 1)
    mtf = spectrum / spectrum[0] / derivative_response / np.sinc(frequencies * BIN)
    side = np.abs(distance) >= 3
    low, high = values[side & (distance < 0)], values[side & (distance > 0)]
    noise = np.sqrt((low.var() + high.var()) / 2) or 1e-12
    return EdgeMeasurement(
        frequencies=frequencies,
        mtf=mtf,
        angle=float(np.degrees(np.arctan(abs(b)))),
        contrast_to_noise=float(abs(high.mean() - low.mean()) / noise),
        window=(origin[0], origin[1], size),
    )


def _qualifies(window: np.ndarray, min_cnr: float) -> float:
    """Score a window as an edge target (0 when it does not qualify)."""
    data, _ = _oriented(window)
    size = data.shape[0]
    a, b, rms = _edge_line(data)
    angle = np.degrees(np.arctan(abs(b)))
    if not (2.0 <= angle <= 40.0) or rms > 0.35:
        return 0.0
    rows, cols = np.mgrid[0:size, 0:size]
    distance = (cols - (a + b * rows)) / np.sqrt(1.0 + b * b)
    centre = a + b * (size - 1) / 2
    if not (size / 3 <= centre <= 2 * size / 3):
        return 0.0  # the edge must cross the middle third, leaving room on both sides
    low, high = data[distance <= -3], data[distance >= 3]
    if low.size < size or high.size < size:
        return 0.0
    contrast = abs(high.mean() - low.mean())
    noise = np.sqrt((low.var() + high.var()) / 2)
    cnr = contrast / (noise or 1e-12)
    return float(cnr) if cnr >= min_cnr else 0.0


def find_edges(
    image: np.ndarray, size: int = 24, *, step: int = 6, min_cnr: float = 12.0, limit: int = 20
) -> list[tuple[int, int]]:
    """Top-left corners of the best non-overlapping edge windows of ``size`` pixels."""
    data = np.asarray(image, dtype=np.float64)
    scored = []
    for row in range(0, data.shape[0] - size + 1, step):
        for col in range(0, data.shape[1] - size + 1, step):
            score = _qualifies(data[row : row + size, col : col + size], min_cnr)
            if score > 0:
                scored.append((score, row, col))
    chosen: list[tuple[int, int]] = []
    for _, row, col in sorted(scored, reverse=True):
        if all(abs(row - r) >= size or abs(col - c) >= size for r, c in chosen):
            chosen.append((row, col))
            if len(chosen) == limit:
                break
    return chosen


def measure_mtf(
    image: np.ndarray, size: int = 24, *, min_cnr: float = 12.0, limit: int = 20
) -> MtfEstimate:
    """Find edge windows in ``image`` and combine their MTF at Nyquist (0.5 cycles/pixel)."""
    data = np.asarray(image, dtype=np.float64)
    corners = find_edges(data, size, min_cnr=min_cnr, limit=limit)
    if not corners:
        raise ValueError("No qualifying edge found; try a larger area or a lower min_cnr.")
    measured = [edge_mtf(data[r : r + size, c : c + size], origin=(r, c)) for r, c in corners]
    values = np.array([m.at(0.5) for m in measured])
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return MtfEstimate(float(median), float((q3 - q1) / 2), measured)
