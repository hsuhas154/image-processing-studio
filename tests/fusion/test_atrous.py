import numpy as np
import pytest

from ipstudio.fusion.atrous import (
    B3_SPLINE,
    decompose,
    levels_for_ratio,
    noise_sigma,
    plane_noise_factor,
)
from ipstudio.spatial.convolution import correlate
from ipstudio.spatial.filters import gaussian_blur


@pytest.mark.parametrize("mode", ["symmetric", "wrap"])
def test_perfect_reconstruction_at_full_resolution(rng, mode):
    image = rng.normal(size=(130, 97, 2))
    result = decompose(image, 3, mode=mode)
    assert all(d.shape == image.shape for d in result.details)
    assert result.approximation.shape == image.shape and result.levels == 3
    np.testing.assert_allclose(result.reconstruct(), image, atol=1e-12)


def test_wrap_mode_is_the_cpp_transform(rng):
    """The C++ code smooths level j with the B3 kernel holed by 2^j, wrapping at the borders."""
    image = rng.normal(size=(64, 80))
    result = decompose(image, 3, mode="wrap")
    current = image
    for level, detail in enumerate(result.details):
        holed = np.zeros(4 * 2**level + 1)
        holed[:: 2**level] = B3_SPLINE
        smoother = correlate(current, np.outer(holed, holed), mode="wrap")
        np.testing.assert_allclose(detail, current - smoother, atol=1e-12)
        current = smoother


def test_details_of_a_constant_image_are_zero():
    result = decompose(np.full((40, 40), 7.0), 2)
    assert all(np.abs(d).max() < 1e-12 for d in result.details)
    np.testing.assert_allclose(result.approximation, 7.0)


def test_levels_for_ratio_matches_the_cpp_rule():
    assert [levels_for_ratio(r) for r in (2, 4, 8)] == [1, 2, 3]
    for bad in (1, 3, 6):
        with pytest.raises(ValueError):
            levels_for_ratio(bad)


def test_plane_noise_factors_and_noise_estimate(rng):
    # Published values for the B3-spline starlet (from simulation): 0.889, 0.200, 0.086.
    exact = [plane_noise_factor(j) for j in (1, 2, 3)]
    assert exact == pytest.approx([0.889, 0.200, 0.086], abs=0.003)
    smooth = gaussian_blur(rng.normal(size=(256, 256)), 6.0) * 400  # little fine detail
    for sigma in (1.0, 5.0):
        assert noise_sigma(smooth + rng.normal(0, sigma, smooth.shape)) == pytest.approx(
            sigma, rel=0.1
        )


def test_validation(rng):
    with pytest.raises(ValueError, match="levels"):
        decompose(rng.normal(size=(32, 32)), 0)
    with pytest.raises(ValueError, match="too small"):
        decompose(rng.normal(size=(16, 16)), 3)
