r"""Co-registration: how far one image's content is displaced from another's, in metres.

Two images of the same ground (PAN and MS of one product, or two sensors) are compared on one
pixel grid: the finer image is carried onto the coarser image's grid using both georeferencings
(a symmetric Gaussian prefilter of half the resolution ratio, then bilinear samples at the
coarse pixel centres; being symmetric, it moves nothing). Whatever displacement remains between
the two is a misregistration, measured two independent ways:

* **phase correlation** (``frequency.phase_correlation``): the peak of the normalized cross-power
  spectrum; uses every pixel, insensitive to contrast. One estimate is biased towards whole
  pixels (by up to 0.15 px): the Hann window, the same for both images, adds a zero-shift
  component. :func:`refined_phase_correlation` removes the bias by shifting the moving image
  back by the estimate (Fourier shift) and measuring what remains, until it is below 0.001 px;
* **SIFT and RANSAC**: keypoints of both images matched (ratio test, mutual check) and a
  translation fitted robustly; uses distinct features, insensitive to changed areas.

A displacement is reported as the moving image's content position minus the reference's:
metres east and north (and pixels of the common grid: right and down). Agreement between the
two methods is the check on each.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from ipstudio.features.matching import match_descriptors, ransac
from ipstudio.features.sift import sift
from ipstudio.frequency.phase_correlation import (
    ShiftEstimate,
    fourier_shift,
    phase_correlation,
)
from ipstudio.restoration.reference_mtf import Grid
from ipstudio.spatial.filters import gaussian_blur

__all__ = [
    "Displacement",
    "Grid",
    "agree",
    "measure_displacement",
    "refined_phase_correlation",
    "resample_to_grid",
]


@dataclass(frozen=True)
class Displacement:
    """Displacement of the moving image's content relative to the reference's."""

    method: str
    east_m: float
    north_m: float
    right_px: float
    down_px: float
    quality: float  # phase correlation peak (0 to 1), or the inlier share of SIFT matches
    support: int  # pixels compared, or SIFT inliers

    @property
    def length_m(self) -> float:
        """Length of the displacement in metres."""
        return float(np.hypot(self.east_m, self.north_m))


def resample_to_grid(
    image: np.ndarray, grid: Grid, target: Grid, shape: tuple[int, int]
) -> np.ndarray:
    """Carry a single-band image onto ``target`` (``shape`` pixels) using both grids.

    A finer image is first smoothed by a Gaussian of half the resolution ratio (in its own
    pixels), then sampled bilinearly at the target pixel centres.
    """
    data = np.asarray(image, dtype=np.float64)
    ratio = target.pixel / grid.pixel
    if ratio > 1.0:
        data = gaussian_blur(data, 0.5 * ratio)
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    x, y = target.centres(rows.ravel() * 1.0, cols.ravel() * 1.0)
    r, c = grid.index(x, y)
    return map_coordinates(data, [r, c], order=1, mode="nearest").reshape(shape)


def refined_phase_correlation(
    reference: np.ndarray, moving: np.ndarray, *, tolerance: float = 1e-3, max_iterations: int = 20
) -> ShiftEstimate:
    """Phase correlation repeated on the moving image shifted back, until the rest is negligible.

    Same convention as :func:`~ipstudio.frequency.phase_correlation.phase_correlation`:
    ``moving(y, x) ~= reference(y - dy, x - dx)``. ``peak`` is that of the last, aligned pair.
    """
    moving = np.asarray(moving, dtype=np.float64)
    dy = dx = 0.0
    for _ in range(max_iterations):
        step = phase_correlation(reference, fourier_shift(moving, -dy, -dx) if dy or dx else moving)
        dy, dx = dy + step.dy, dx + step.dx
        if step.magnitude < tolerance:
            break
    return ShiftEstimate(dy=dy, dx=dx, peak=step.peak)


def measure_displacement(
    reference: np.ndarray, moving: np.ndarray, pixel_m: float = 1.0, max_features: int = 5000
) -> list[Displacement]:
    """Measure the displacement of ``moving`` relative to ``reference`` (same grid) both ways.

    SIFT keeps the ``max_features`` strongest keypoints of each image (0: all of them); matching
    costs grow with the product of the two counts.
    """
    reference = np.asarray(reference, dtype=np.float64)
    moving = np.asarray(moving, dtype=np.float64)
    found = []
    estimate = refined_phase_correlation(reference, moving)
    found.append(
        Displacement(
            "phase correlation",
            estimate.dx * pixel_m,
            -estimate.dy * pixel_m,
            estimate.dx,
            estimate.dy,
            estimate.peak,
            reference.size,
        )
    )
    a, b = sift(reference, max_features), sift(moving, max_features)
    ia, ib = match_descriptors(b.descriptors, a.descriptors)
    if len(ia) >= 3:
        fit = ransac(b.xy[ia], a.xy[ib], "translation", threshold=1.0)
        right, down = -fit.matrix[0, 2], -fit.matrix[1, 2]  # maps moving onto reference
        found.append(
            Displacement(
                "SIFT + RANSAC",
                right * pixel_m,
                -down * pixel_m,
                right,
                down,
                fit.count / len(ia),
                fit.count,
            )
        )
    return found


def agree(found: list[Displacement], tolerance_px: float = 0.5) -> bool:
    """Whether both methods ran and agree within ``tolerance_px`` pixels of the common grid."""
    if len(found) < 2:
        return False
    a, b = found[0], found[1]
    return bool(np.hypot(a.right_px - b.right_px, a.down_px - b.down_px) <= tolerance_px)
