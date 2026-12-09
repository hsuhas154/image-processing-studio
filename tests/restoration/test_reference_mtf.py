import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from ipstudio.restoration.reference_mtf import Grid, fit_reference_mtf, spectral_weights
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def scene(rng):
    """A 1.5 m textured scene: fine and coarse texture plus 60 m blocks (fields)."""
    n = 700
    texture = gaussian_blur(rng.normal(size=(n, n)), 2.0) * 3
    broad = gaussian_blur(rng.normal(size=(n, n)), 12.0) * 20
    blocks = np.kron(rng.normal(size=(n // 40 + 1, n // 40 + 1)), np.ones((40, 40)))[:n, :n]
    return texture + broad + 2 * blocks


FINE = Grid(600000.0, 4800000.0, 1.5)


def _coarse(scene, pixel, sigma_m, shift, rng):
    size = int(600 / pixel)  # a 600 m square, inside the 1050 m scene with margins
    grid = Grid(FINE.x0 + 150.0, FINE.y0 - 150.0, pixel)
    rows, cols = np.mgrid[0:size, 0:size]
    x, y = grid.centres(rows.ravel() * 1.0, cols.ravel() * 1.0)
    r, c = FINE.index(x + shift[0], y + shift[1])
    blurred = gaussian_blur(scene, sigma_m / FINE.pixel)
    values = map_coordinates(blurred, [r, c], order=3).reshape(size, size)
    return 50 + 3 * values + rng.normal(0, 0.3, values.shape), grid


@pytest.mark.parametrize(("pixel", "gain"), [(10.0, 0.27), (15.0, 0.15)])
def test_recovers_blur_and_shift(scene, rng, pixel, gain):
    sigma = pixel * np.sqrt(-2 * np.log(gain)) / np.pi
    coarse, grid = _coarse(scene, pixel, sigma, (3.7, -2.2), rng)
    fit = fit_reference_mtf(scene, FINE, coarse, grid)
    assert fit.nyquist_gain == pytest.approx(gain, abs=0.015)
    assert fit.shift_m == pytest.approx((3.7, -2.2), abs=0.3)
    assert fit.gains[0] == pytest.approx(3.0, rel=0.02) and fit.correlation > 0.99


def test_reference_blur_is_removed_in_quadrature(scene, rng):
    sigma, own = 6.0, 2.0
    coarse, grid = _coarse(scene, 10.0, sigma, (0.0, 0.0), rng)
    softened = gaussian_blur(scene, own / FINE.pixel)  # a reference with a blur of its own
    fit = fit_reference_mtf(softened, FINE, coarse, grid, reference_sigma_m=own)
    assert fit.sigma_m == pytest.approx(sigma, rel=0.03)


def test_changed_pixels_are_left_out(scene, rng):
    coarse, grid = _coarse(scene, 10.0, 5.0, (0.0, 0.0), rng)
    coarse[10:16, 10:16] += 400  # a field that changed between the dates
    fit = fit_reference_mtf(scene, FINE, coarse, grid)
    assert fit.used < 0.995 and fit.sigma_m == pytest.approx(5.0, rel=0.03)


def test_coarse_window_must_fit_inside_the_reference(scene, rng):
    coarse, _ = _coarse(scene, 10.0, 5.0, (0.0, 0.0), rng)
    outside = Grid(FINE.x0 - 50.0, FINE.y0, 10.0)
    with pytest.raises(ValueError, match="inside"):
        fit_reference_mtf(scene, FINE, coarse, outside)


def test_spectral_weights_mix_bands_into_the_reference_response(scene, rng):
    # Two coarse bands; the reference looks like 0.7 band A + 0.3 band B.
    grid = Grid(FINE.x0 + 150.0, FINE.y0 - 150.0, 10.0)
    a, _ = _coarse(scene, 10.0, 4.0, (0.0, 0.0), rng)
    b = 3 * a[::-1, :] + 20  # a band with a different spatial pattern
    rows, cols = np.mgrid[0 : a.shape[0], 0 : a.shape[1]]
    x, y = grid.centres(rows.ravel() * 1.0, cols.ravel() * 1.0)
    # Build a fine reference whose smoothed version equals 0.7 a + 0.3 b on the coarse grid.
    mixture = (0.7 * a + 0.3 * b).ravel()
    fine = np.zeros_like(scene)
    r, c = FINE.index(x, y)
    fine[np.round(r).astype(int), np.round(c).astype(int)] = mixture
    weights = spectral_weights(fine, FINE, np.stack([a, b], axis=2), grid, smoothing_m=1.0)
    assert weights.sum() == pytest.approx(1.0) and weights.min() >= 0
