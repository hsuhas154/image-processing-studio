import numpy as np
import pytest

from ipstudio.frequency.frequency_filters import FilterSpec, apply_transfer
from ipstudio.frequency.phase_correlation import fourier_shift, phase_correlation


@pytest.fixture
def texture(rng):
    return apply_transfer(
        rng.normal(size=(128, 160)), FilterSpec("lowpass", "gaussian", 0.15).transfer
    )


@pytest.mark.parametrize(("dy", "dx"), [(0, 0), (5, -12), (-30, 7)])
def test_integer_shift_exact(texture, dy, dx):
    moved = np.roll(texture, (dy, dx), axis=(0, 1))
    est = phase_correlation(texture, moved, window=False)
    assert (round(est.dy, 6), round(est.dx, 6)) == (dy, dx)
    assert est.peak == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(("dy", "dx"), [(0.25, -0.5), (3.4, 1.7), (-2.6, -0.3)])
def test_subpixel_shift(texture, dy, dx):
    moved = fourier_shift(texture, dy, dx)
    est = phase_correlation(texture, moved)
    assert est.dy == pytest.approx(dy, abs=0.15) and est.dx == pytest.approx(dx, abs=0.15)


def test_robust_to_noise_and_contrast(texture, rng):
    moved = (
        3.0 * np.roll(texture, (4, -9), axis=(0, 1)) + 500 + rng.normal(size=texture.shape) * 0.1
    )
    est = phase_correlation(texture, moved)
    assert (round(est.dy), round(est.dx)) == (4, -9)


def test_fourier_shift_integer_equals_roll(texture):
    np.testing.assert_allclose(
        fourier_shift(texture, 3, -5), np.roll(texture, (3, -5), axis=(0, 1)), atol=1e-10
    )
