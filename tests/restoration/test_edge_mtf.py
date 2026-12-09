import numpy as np
import pytest
from scipy.special import ndtr

from ipstudio.restoration.degradation import gaussian_sigma_for_mtf
from ipstudio.restoration.edge_mtf import edge_mtf, find_edges, measure_mtf


def _edge(size, angle, sigma, noise=0.0, rng=None, transpose=False):
    """Point-sampled blurred edge: its MTF is exactly exp(-2 pi^2 sigma^2 f^2)."""
    y, x = np.mgrid[0:size, 0:size].astype(float)
    t, c = np.radians(angle), size / 2
    image = 100 + 200 * ndtr(((x - c) * np.cos(t) - (y - c) * np.sin(t)) / sigma)
    if noise:
        image = image + rng.normal(0, noise, image.shape)
    return image.T if transpose else image


@pytest.mark.parametrize("gain", [0.1, 0.2, 0.3, 0.45])
@pytest.mark.parametrize("angle", [4, 12, 20, 25, 35])
def test_recovers_a_known_mtf_at_nyquist(gain, angle):
    sigma = gaussian_sigma_for_mtf(gain)
    measured = edge_mtf(_edge(32, angle, sigma))
    assert measured.at(0.5) == pytest.approx(gain, abs=0.02)
    assert measured.angle == pytest.approx(angle, abs=0.1)
    assert measured.mtf[0] == pytest.approx(1.0)


def test_orientation_and_polarity_do_not_matter():
    sigma = gaussian_sigma_for_mtf(0.2)
    reference = edge_mtf(_edge(32, 8, sigma)).at(0.5)
    assert edge_mtf(_edge(32, 8, sigma, transpose=True)).at(0.5) == pytest.approx(
        reference, abs=0.01
    )
    assert edge_mtf(-_edge(32, 8, sigma)).at(0.5) == pytest.approx(reference, abs=1e-9)


def test_noise_is_tolerated_over_several_edges(rng):
    sigma = gaussian_sigma_for_mtf(0.2)
    values = [edge_mtf(_edge(32, a, sigma, 5.0, rng)).at(0.5) for a in np.linspace(4, 38, 18)]
    assert np.median(values) == pytest.approx(0.2, abs=0.03)  # contrast-to-noise 40


def test_finds_and_measures_edges_in_a_scene(rng):
    sigma = gaussian_sigma_for_mtf(0.25)
    scene = rng.normal(150, 2, (96, 96))
    scene[16:48, 16:48] = _edge(32, 9, sigma, 2.0, rng)  # one edge target in flat noise
    corners = find_edges(scene, 24)
    assert len(corners) >= 1
    row, col = corners[0]
    assert 10 <= row <= 30 and 10 <= col <= 30
    estimate = measure_mtf(scene, 24)
    assert estimate.nyquist == pytest.approx(0.25, abs=0.05)
    with pytest.raises(ValueError, match="No qualifying edge"):
        measure_mtf(rng.normal(0, 1, (64, 64)), 24)
