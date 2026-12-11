r"""Histogram of oriented gradients (HOG; Dalal and Triggs, 2005).

A HOG describes local shape by where gradients point:

1. gradients by central differences ``[-1, 0, 1]`` (zero on the image's outer rows and
   columns); for several bands, each pixel takes the band with the strongest gradient;
2. unsigned orientations ``0 <= theta < 180`` degrees, split into ``orientations`` bins;
3. in every ``cell x cell`` pixel cell, a histogram of orientations weighted by gradient
   magnitude, divided by the cell's area. With ``interpolate=True`` (Dalal and Triggs) each
   pixel shares its vote between the two nearest bin centres, so a slight rotation changes the
   histogram smoothly; with ``False`` (as scikit-image) it votes for one bin only;
4. cells grouped into overlapping ``block x block`` blocks (stride one cell), each block's
   vector normalized by L2-Hys: divided by its L2 norm, clipped at 0.2, normalized again. The
   normalization makes the descriptor insensitive to local contrast (illumination).

:func:`hog_image` draws each cell's histogram as a star of line segments along the edges
(perpendicular to the gradients), brighter for stronger bins.
"""

from __future__ import annotations

import numpy as np

from ipstudio.core.validation import as_float_image

__all__ = ["cell_histograms", "hog", "hog_image", "normalize_blocks"]

EPS = 1e-5


def _gradient(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central differences along rows and columns, zero on the outer rows and columns."""
    g_row = np.zeros_like(data)
    g_col = np.zeros_like(data)
    g_row[1:-1] = data[2:] - data[:-2]
    g_col[:, 1:-1] = data[:, 2:] - data[:, :-2]
    return g_row, g_col


def cell_histograms(
    image: np.ndarray, cell: int = 8, orientations: int = 9, *, interpolate: bool = True
) -> np.ndarray:
    """Orientation histograms of every whole cell, ``(cells_down, cells_across, orientations)``."""
    data = as_float_image(image)
    if data.ndim == 3:  # several bands: the strongest gradient at each pixel
        rows, cols = zip(*(_gradient(data[:, :, b]) for b in range(data.shape[2])), strict=True)
        g_row, g_col = np.stack(rows, axis=2), np.stack(cols, axis=2)
        best = np.argmax(np.hypot(g_row, g_col), axis=2)[:, :, None]
        g_row = np.take_along_axis(g_row, best, axis=2)[:, :, 0]
        g_col = np.take_along_axis(g_col, best, axis=2)[:, :, 0]
    else:
        g_row, g_col = _gradient(data)
    magnitude = np.hypot(g_row, g_col)
    angle = np.rad2deg(np.arctan2(g_row, g_col)) % 180.0
    cells_down, cells_across = data.shape[0] // cell, data.shape[1] // cell
    if cells_down == 0 or cells_across == 0:
        raise ValueError(f"The image is smaller than one {cell} x {cell} cell.")
    height, width = cells_down * cell, cells_across * cell
    magnitude, angle = magnitude[:height, :width], angle[:height, :width]
    width_deg = 180.0 / orientations
    votes = np.zeros((height, width, orientations))
    rows, cols = np.mgrid[0:height, 0:width]
    if interpolate:
        position = angle / width_deg - 0.5  # bin centres at (i + 0.5) * width
        low = np.floor(position).astype(int)
        share = position - low
        np.add.at(votes, (rows, cols, low % orientations), magnitude * (1.0 - share))
        np.add.at(votes, (rows, cols, (low + 1) % orientations), magnitude * share)
    else:
        index = np.minimum((angle / width_deg).astype(int), orientations - 1)
        votes[rows, cols, index] = magnitude
    histograms = votes.reshape(cells_down, cell, cells_across, cell, orientations).sum(axis=(1, 3))
    return histograms / (cell * cell)


def normalize_blocks(histograms: np.ndarray, block: int = 3) -> np.ndarray:
    """L2-Hys normalized blocks, ``(blocks_down, blocks_across, block, block, orientations)``."""
    cells_down, cells_across, orientations = histograms.shape
    blocks_down, blocks_across = cells_down - block + 1, cells_across - block + 1
    if blocks_down < 1 or blocks_across < 1:
        raise ValueError(f"Fewer than {block} x {block} cells: no block fits.")
    out = np.empty((blocks_down, blocks_across, block, block, orientations))
    for r in range(blocks_down):
        for c in range(blocks_across):
            values = histograms[r : r + block, c : c + block]
            values = values / np.sqrt(np.sum(values**2) + EPS**2)
            values = np.minimum(values, 0.2)
            out[r, c] = values / np.sqrt(np.sum(values**2) + EPS**2)
    return out


def hog(
    image: np.ndarray,
    cell: int = 8,
    block: int = 3,
    orientations: int = 9,
    *,
    interpolate: bool = True,
    feature_vector: bool = True,
) -> np.ndarray:
    """Return the HOG descriptor: normalized blocks, flattened unless ``feature_vector`` is off."""
    blocks = normalize_blocks(
        cell_histograms(image, cell, orientations, interpolate=interpolate), block
    )
    return blocks.ravel() if feature_vector else blocks


def hog_image(histograms: np.ndarray, cell: int = 8) -> np.ndarray:
    """Draw each cell's histogram as line segments along its edge directions (for display)."""
    cells_down, cells_across, orientations = histograms.shape
    canvas = np.zeros((cells_down * cell, cells_across * cell))
    radius = cell / 2 - 1
    t = np.linspace(-radius, radius, 4 * cell)
    for k in range(orientations):
        theta = np.pi * (k + 0.5) / orientations  # bin centre: gradient direction
        along_r, along_c = np.cos(theta), -np.sin(theta)  # perpendicular: the edge
        offsets_r = np.rint(t * along_r).astype(int)
        offsets_c = np.rint(t * along_c).astype(int)
        for r in range(cells_down):
            for c in range(cells_across):
                rr = r * cell + cell // 2 + offsets_r
                cc = c * cell + cell // 2 + offsets_c
                inside = (rr >= 0) & (rr < canvas.shape[0]) & (cc >= 0) & (cc < canvas.shape[1])
                np.maximum.at(canvas, (rr[inside], cc[inside]), histograms[r, c, k])
    return canvas
