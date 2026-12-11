import numpy as np
import pytest

from ipstudio.features.registration import (
    Grid,
    measure_displacement,
    refined_phase_correlation,
    resample_to_grid,
)
from ipstudio.frequency.phase_correlation import fourier_shift, phase_correlation
from ipstudio.spatial.filters import gaussian_blur

FINE = Grid(600000.0, 4800000.0, 1.5)
COARSE = Grid(600300.0, 4799700.0, 10.0)


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(1)
    parts = [gaussian_blur(rng.normal(size=(1200, 1200)), s) * a for s, a in ((1.5, 20), (6, 80))]
    return 500 + sum(parts)


def test_resample_onto_the_same_grid_is_the_identity(scene):
    np.testing.assert_allclose(resample_to_grid(scene, FINE, FINE, scene.shape), scene)


def test_refinement_removes_the_whole_pixel_bias(scene):
    reference = scene[:256, :256]
    moving = fourier_shift(reference, 0.3, -0.45)
    single = phase_correlation(reference, moving)
    refined = refined_phase_correlation(reference, moving)
    assert abs(refined.dy - 0.3) < 0.01 and abs(refined.dx + 0.45) < 0.01
    assert abs(refined.dy - 0.3) < abs(single.dy - 0.3)


@pytest.mark.parametrize("east, north", [(-4.0, 7.0), (2.5, -1.5), (13.0, 3.0)])
def test_both_methods_measure_a_known_displacement_in_metres(scene, east, north):
    reference = resample_to_grid(scene, FINE, COARSE, (120, 120))
    displaced = Grid(FINE.x0 + east, FINE.y0 + north, FINE.pixel)  # content moved east, north
    moving = resample_to_grid(scene, displaced, COARSE, (120, 120))
    found = {d.method: d for d in measure_displacement(reference, moving, COARSE.pixel)}
    assert set(found) == {"phase correlation", "SIFT + RANSAC"}
    for d in found.values():
        assert d.east_m == pytest.approx(east, abs=0.3)
        assert d.north_m == pytest.approx(north, abs=0.3)
        assert d.right_px == pytest.approx(east / 10, abs=0.03)
        assert d.down_px == pytest.approx(-north / 10, abs=0.03)
    assert found["SIFT + RANSAC"].quality > 0.9
