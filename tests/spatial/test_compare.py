import numpy as np
import pytest

from ipstudio.spatial.compare import cutoff_to_sigma, gaussian_agreement, sigma_to_cutoff


def test_sigma_cutoff_conversion():
    assert sigma_to_cutoff(2.0) == pytest.approx(1 / (4 * np.pi))
    assert cutoff_to_sigma(sigma_to_cutoff(3.7)) == pytest.approx(3.7)
    with pytest.raises(ValueError):
        sigma_to_cutoff(0.0)


@pytest.mark.parametrize("boundary", ["wrap", "symmetric"])
@pytest.mark.parametrize("sigma", [2.0, 4.0, 8.0])
def test_spatial_and_frequency_gaussians_agree(rng, boundary, sigma):
    from ipstudio.io.samples import synthetic_scene

    scene = synthetic_scene(256, seed=2)
    # Up to the kernel's truncation at 4 sigma (about 6e-5 of its mass).
    assert gaussian_agreement(scene, sigma, boundary=boundary) < 1e-4
    # A longer kernel shrinks the difference further: it is the truncation.
    assert gaussian_agreement(scene, sigma, boundary=boundary, truncate=6.0) < 1e-7
