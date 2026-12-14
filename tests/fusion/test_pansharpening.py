import numpy as np
import pytest

from ipstudio.evaluation.pansharpening_metrics import ergas, sam, spatial_correlation
from ipstudio.evaluation.wald import evaluate_reduced, reduce_pair
from ipstudio.fusion.pansharpening import (
    METHODS,
    Prepared,
    Statistics,
    apply_method,
    pansharpen,
    prepare,
)
from ipstudio.fusion.resolution import Geometry, degrade_to_ms, upsample_to_pan
from ipstudio.spatial.filters import gaussian_blur

GEOMETRY = Geometry(4, (-0.5, -0.5), 2.0)
SHARPENING = [m for m in METHODS if m != "Interpolated MS"]


@pytest.fixture
def scene(rng):
    """Four reflectance bands at PAN resolution: red and green alike, near infrared its own."""
    size = (256, 256)
    common, plants = (
        sum(gaussian_blur(rng.normal(size=size), s) * s for s in (0.8, 2.0, 6.0)) for _ in range(2)
    )
    bands = [0.12 + 0.02 * common, 0.10 + 0.015 * common, 0.08 + 0.01 * common]
    return np.dstack([*bands, 0.30 + 0.04 * plants])


@pytest.fixture
def pair(scene):
    pan = scene[:, :, :3] @ np.array([0.5, 0.3, 0.2])
    return pan, degrade_to_ms(scene, GEOMETRY)


def test_every_method_sharpens(scene, pair):
    plain = pansharpen(*pair, GEOMETRY, "Interpolated MS")
    for method in SHARPENING:
        fused = pansharpen(*pair, GEOMETRY, method)
        assert fused.shape == scene.shape
        before = spatial_correlation(scene[:, :, :3], plain[:, :, :3])
        assert spatial_correlation(scene[:, :, :3], fused[:, :, :3]) > before + 0.2, method


def test_regression_leaves_an_unrelated_band_alone(scene, pair):
    """Near infrared shares nothing with this PAN: contrast matching injects false detail."""
    errors = {
        m: np.sqrt(np.mean((pansharpen(*pair, GEOMETRY, m) - scene)[:, :, 3] ** 2))
        for m in ("Interpolated MS", "MTF filter, regression", "MTF filter, additive")
    }
    assert errors["MTF filter, regression"] < 1.02 * errors["Interpolated MS"]
    assert errors["MTF filter, additive"] > 1.2 * errors["Interpolated MS"]


def test_regression_is_the_most_accurate(scene, pair):
    score = {m: ergas(scene, pansharpen(*pair, GEOMETRY, m), 4) for m in METHODS}
    assert min(score, key=score.get) in ("MTF filter, regression", "Gram-Schmidt, adaptive")
    assert score["MTF filter, regression"] < 0.8 * score["Interpolated MS"]


def test_a_pan_without_new_detail_changes_nothing(pair):
    """When the PAN equals its own smooth version there is nothing to inject."""
    prepared = prepare(*pair, GEOMETRY)
    flat = Prepared(prepared.pan_low, prepared.pan_low, prepared.ms)
    for method in ("MTF filter, additive", "MTF filter, regression", "MTF filter, proportional"):
        fused = apply_method(method, flat, Statistics.of(flat), 4)
        np.testing.assert_allclose(fused, prepared.ms, atol=1e-12)


@pytest.mark.parametrize("method", SHARPENING)
def test_strength_scales_the_detail(pair, method):
    plain, half, full = (pansharpen(*pair, GEOMETRY, method, strength=a) for a in (0.0, 0.5, 1.0))
    np.testing.assert_allclose(plain, upsample_to_pan(pair[1], GEOMETRY), atol=1e-12)
    np.testing.assert_allclose(half, (plain + full) / 2, atol=1e-12)


def test_proportional_gains_keep_the_spectral_direction(pair):
    plain = pansharpen(*pair, GEOMETRY, "Interpolated MS")
    for method in ("MTF filter, proportional", "A trous, proportional"):
        assert sam(plain, pansharpen(*pair, GEOMETRY, method)) < 1e-6
    assert sam(plain, pansharpen(*pair, GEOMETRY, "PCA")) > 0.5


def test_mtf_methods_take_any_ratio(scene):
    geometry = Geometry(3, (0.0, 0.0), 1.5)
    cut = scene[:255, :255]
    pan, ms = cut[:, :, 0], degrade_to_ms(cut, geometry)
    assert ergas(cut, pansharpen(pan, ms, geometry), 3) < ergas(
        cut, pansharpen(pan, ms, geometry, "Interpolated MS"), 3
    )
    with pytest.raises(ValueError):
        pansharpen(pan, ms, geometry, "A trous, additive")


def test_reduced_pair_has_the_right_answer(pair):
    """The degraded PAN is as sharp as the reference, so a band equal to the PAN comes back."""
    pan, ms = pair
    both = np.dstack([degrade_to_ms(pan, GEOMETRY), ms[:, :, 3]])
    reduced = reduce_pair(pan, both, GEOMETRY)
    np.testing.assert_allclose(reduced.pan, reduced.reference[:, :, 0], atol=1e-12)
    assert reduced.ms.shape == (16, 16, 2) and reduced.geometry.offset == (0.0, 0.0)


def test_reduced_scores(pair):
    reduced = reduce_pair(*pair, GEOMETRY)
    bands = ("red", "green", "blue", "nir")
    perfect = evaluate_reduced(reduced, reduced.reference, bands)
    assert perfect["ERGAS"] == 0 and perfect["SAM"] == 0 and perfect["NDVI error"] == 0
    assert perfect["Q"] == pytest.approx(1) and perfect["sCC"] == pytest.approx(1)
    assert evaluate_reduced(reduced, reduced.reference)["NDVI error"] is None


def test_validation(pair):
    pan, ms = pair
    with pytest.raises(ValueError):
        pansharpen(pan[:-1], ms, GEOMETRY)
    with pytest.raises(ValueError):
        pansharpen(pan, ms[:, :, 0], GEOMETRY)
    with pytest.raises(ValueError):
        pansharpen(pan, ms, GEOMETRY, "best")
