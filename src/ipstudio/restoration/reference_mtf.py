r"""Measure a coarse sensor's MTF against a much sharper image of the same ground.

If a fine image (here SPOT 6 PAN, 1.5 m) is sharp at the coarse sensor's frequencies, the coarse
image (Sentinel-2 at 10 m, Landsat 8 PAN at 15 m) is the fine one blurred by the coarse sensor's
PSF and sampled on its grid:

.. math:: c(\mathbf{x}) \approx a + b \, (f * g_\sigma)(\mathbf{x} + \mathbf{s}),

with a radiometric gain and offset ``(a, b)`` (different bands and calibration), a Gaussian
``g_sigma`` and a small geolocation offset ``s``. The fit searches ``sigma`` (a golden-section
search; each trial blurs the fine image once) and, for each trial, ``s`` (Nelder-Mead on
resampling, which is cheap); ``(a, b)`` are solved in closed form. Pixels whose residual exceeds
three robust standard deviations (changes between the dates, clouds) are dropped and the fit
repeated.

The fine image has a blur of its own, ``sigma_ref``; Gaussians add in quadrature, so the coarse
sensor's width is ``sqrt(sigma^2 + sigma_ref^2)``. Its MTF at the coarse Nyquist frequency
``f_N = 1 / (2 p)`` (``p`` its pixel size) is ``exp(-2 pi^2 sigma^2 f_N^2)``.

Unlike edges, the fit uses every pixel, so soft natural edges do not bias it. It does need the
two images to agree spectrally: detail the reference shows but the coarse band does not cannot
be matched by any blur, and the least-squares fit absorbs it by blurring more, reading the MTF
low (Sentinel-2B green against SPOT 6 PAN, 450 to 745 nm: 0.16, published 0.27).
:func:`spectral_weights` mixes the coarse bands to resemble the reference, with weights fitted
on heavily smoothed images; it matches the colours of whole land covers but not the texture
within them, and the Sentinel-2B mixture still read 0.15. Giving the reference the colour of each
coarse band instead (``PAN x MS_k / lowpass(PAN)``) depends on how well the low-pass matches
the MS bands' blur (Sentinel-2 green read 0.24 or 0.33 for two reasonable low-passes).

So with a reference of different spectral response the method brackets the truth rather than
measuring it; spectral mismatch biases it low. It is exact when the two bands agree (tests).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize, minimize_scalar, nnls

from ipstudio.spatial.filters import gaussian_blur

__all__ = ["Grid", "ReferenceMtf", "fit_reference_mtf", "spectral_weights"]

#: Pixels beyond this many robust standard deviations from the fit are left out.
OUTLIER_SIGMAS = 3.0


@dataclass(frozen=True)
class Grid:
    """A north-up pixel grid: top-left corner ``(x0, y0)`` in metres and pixel size ``pixel``."""

    x0: float
    y0: float
    pixel: float

    @classmethod
    def from_affine(cls, transform) -> Grid:
        """Build from a rasterio ``Affine`` (no rotation, square pixels)."""
        if transform.b or transform.d or abs(abs(transform.e) - transform.a) > 1e-9:
            raise ValueError("Only north-up grids with square pixels are supported.")
        return cls(transform.c, transform.f, transform.a)

    def centres(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map coordinates ``(x, y)`` of pixel centres."""
        return self.x0 + (cols + 0.5) * self.pixel, self.y0 - (rows + 0.5) * self.pixel

    def index(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Continuous ``(row, col)`` array coordinates of map points (centres at integers)."""
        return (self.y0 - y) / self.pixel - 0.5, (x - self.x0) / self.pixel - 0.5


@dataclass(frozen=True)
class ReferenceMtf:
    """Result of the fit."""

    sigma_m: float  # coarse sensor's Gaussian PSF width in metres (reference blur removed)
    nyquist_gain: float  # its MTF at the coarse Nyquist frequency
    shift_m: tuple[float, float]  # (dx, dy) geolocation offset of the coarse grid, metres
    gains: tuple[float, ...]  # one per reference band
    offset: float
    correlation: float  # between the coarse image and the fitted model
    used: float  # share of pixels kept after removing outliers
    at_bound: bool  # the width reached the search limit: the fit failed, discard it


def _linear_fit(model: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Least squares ``target ~ offset + model @ gains`` with non-negative gains.

    A mixture of spectral bands has non-negative weights; unconstrained, a fit can give some
    bands negative weights and use their differences (artefacts rather than signal). Centring
    the columns removes the offset, and the gains come from an active-set NNLS solve (fast).
    """
    mean_model, mean_target = model.mean(axis=0), float(target.mean())
    gains, _ = nnls(model - mean_model, target - mean_target)
    offset = mean_target - float(mean_model @ gains)
    return gains, offset, target - (offset + model @ gains)


def spectral_weights(
    fine: np.ndarray,
    fine_grid: Grid,
    coarse_bands: np.ndarray,
    coarse_grid: Grid,
    smoothing_m: float = 30.0,
) -> np.ndarray:
    """Non-negative weights that mix the coarse bands into the fine image's spectral response.

    Both images are blurred by ``smoothing_m`` metres first, far more than either sensor's own
    blur, so the regression sees only the spectral relation (the land covers' colours), not the
    sharpness that the MTF fit is to measure afterwards. The weights sum to 1.
    """
    bands = np.asarray(coarse_bands, dtype=np.float64)
    if bands.ndim == 2:
        bands = bands[:, :, None]
    rows, cols = np.mgrid[0 : bands.shape[0], 0 : bands.shape[1]]
    x, y = coarse_grid.centres(rows.ravel() * 1.0, cols.ravel() * 1.0)
    r, c = fine_grid.index(x, y)
    smooth_fine = gaussian_blur(np.asarray(fine, dtype=np.float64), smoothing_m / fine_grid.pixel)
    target = map_coordinates(smooth_fine, [r, c], order=1, mode="nearest")
    smooth = gaussian_blur(bands, smoothing_m / coarse_grid.pixel).reshape(-1, bands.shape[2])
    weights, _, _ = _linear_fit(smooth, target)
    return weights / (weights.sum() or 1.0)


def fit_reference_mtf(
    fine: np.ndarray,
    fine_grid: Grid,
    coarse: np.ndarray,
    coarse_grid: Grid,
    *,
    reference_sigma_m: float = 0.0,
    sigma_bounds_m: tuple[float, float] | None = None,
    max_shift_m: float | None = None,
) -> ReferenceMtf:
    """Fit the coarse sensor's Gaussian PSF width and geolocation offset (see module docs).

    Parameters
    ----------
    fine : np.ndarray
        Reference image, one band or several (bands last); the fit combines the bands linearly
        with non-negative weights.
    fine_grid, coarse_grid : Grid
        Georeferencing of both images, in the same projected coordinate system.
    coarse : np.ndarray
        Single-band image whose pixels (plus margins for blur and shift) lie inside ``fine``.
    reference_sigma_m : float
        The fine image's own Gaussian blur width, removed in quadrature.
    sigma_bounds_m : tuple of float, optional
        Search range for the width; by default 0.1 to 1.5 coarse pixels.
    max_shift_m : float, optional
        Largest geolocation offset considered; by default two coarse pixels.
    """
    fine = np.asarray(fine, dtype=np.float64)
    if fine.ndim == 2:
        fine = fine[:, :, None]
    target = np.asarray(coarse, dtype=np.float64).ravel()
    p = coarse_grid.pixel
    sigma_bounds_m = sigma_bounds_m or (0.1 * p, 1.5 * p)
    max_shift_m = 2.0 * p if max_shift_m is None else max_shift_m
    rows, cols = np.mgrid[0 : coarse.shape[0], 0 : coarse.shape[1]]
    x, y = coarse_grid.centres(rows.ravel().astype(float), cols.ravel().astype(float))
    margin = (3 * sigma_bounds_m[1] + max_shift_m) / fine_grid.pixel + 2
    r0, c0 = fine_grid.index(x, y)
    if (
        r0.min() < margin
        or c0.min() < margin
        or r0.max() > fine.shape[0] - 1 - margin
        or c0.max() > fine.shape[1] - 1 - margin
    ):
        raise ValueError("The coarse pixels (plus blur and shift margins) must lie inside fine.")
    keep = np.ones(target.size, dtype=bool)

    def sample(blurred: np.ndarray, shift: np.ndarray) -> np.ndarray:
        r, c = fine_grid.index(x + shift[0], y + shift[1])
        return np.column_stack(
            [
                map_coordinates(blurred[:, :, k], [r, c], order=1, mode="nearest")
                for k in range(blurred.shape[2])
            ]
        )

    def misfit(model: np.ndarray) -> float:
        _, _, residual = _linear_fit(model[keep], target[keep])
        return float(np.mean(residual**2))

    def best_shift(blurred: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, float]:
        result = minimize(
            lambda s: misfit(sample(blurred, s)) + (np.abs(s) > max_shift_m).any() * 1e30,
            start,
            method="Nelder-Mead",
            options={"xatol": 0.05, "fatol": 1e-12, "initial_simplex": _simplex(start, p / 4)},
        )
        return result.x, float(result.fun)

    shift = np.zeros(2)
    for _ in range(2):  # second round after removing outliers
        found: dict[float, np.ndarray] = {}

        def cost(sigma_m: float, start=shift, found=found) -> float:
            blurred = gaussian_blur(fine, sigma_m / fine_grid.pixel)
            found[sigma_m], value = best_shift(blurred, start)
            return value

        search = minimize_scalar(
            cost, bounds=sigma_bounds_m, method="bounded", options={"xatol": 0.01 * p}
        )
        sigma_fit = float(search.x)
        shift = found.get(sigma_fit, shift)
        model = sample(gaussian_blur(fine, sigma_fit / fine_grid.pixel), shift)
        gains, offset, residual = _linear_fit(model[keep], target[keep])
        fitted = offset + model @ gains
        full = target - fitted
        spread = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        keep = np.abs(full - np.median(residual)) <= OUTLIER_SIGMAS * spread

    sigma = float(np.sqrt(sigma_fit**2 + reference_sigma_m**2))
    nyquist = 1.0 / (2.0 * p)
    return ReferenceMtf(
        sigma_m=sigma,
        nyquist_gain=float(np.exp(-2 * np.pi**2 * sigma**2 * nyquist**2)),
        shift_m=(float(shift[0]), float(shift[1])),
        gains=tuple(float(g) for g in gains),
        offset=offset,
        correlation=float(np.corrcoef(fitted[keep], target[keep])[0, 1]),
        used=float(keep.mean()),
        at_bound=bool(
            sigma_fit <= sigma_bounds_m[0] * 1.02 or sigma_fit >= sigma_bounds_m[1] * 0.98
        ),
    )


def _simplex(start: np.ndarray, step: float) -> np.ndarray:
    return start + np.array([[0.0, 0.0], [step, 0.0], [0.0, step]])
