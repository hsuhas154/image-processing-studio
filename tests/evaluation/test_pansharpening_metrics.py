import numpy as np
import pytest

from ipstudio.evaluation.pansharpening_metrics import (
    d_lambda,
    d_s,
    ergas,
    q_index,
    qnr,
    sam,
    spatial_correlation,
)
from ipstudio.evaluation.wald import evaluate_full
from ipstudio.fusion.pansharpening import pansharpen
from ipstudio.fusion.resolution import Geometry, degrade_to_ms
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def image(rng):
    base = gaussian_blur(rng.normal(size=(160, 160)), 1.5)
    return np.dstack([0.3 + 0.1 * k * base + 0.02 * rng.normal(size=base.shape) for k in (1, 2, 3)])


def test_identical_images_are_perfect(image):
    assert sam(image, image) == 0 and ergas(image, image, 4) == 0
    assert q_index(image, image) == pytest.approx(1.0)
    assert spatial_correlation(image, image) == pytest.approx(1.0)


def test_sam_is_an_angle_and_ignores_brightness(image):
    assert sam(image, 3 * image) == pytest.approx(0, abs=1e-6)
    x, y = np.zeros((4, 4, 2)), np.zeros((4, 4, 2))
    x[..., 0], y[..., :] = 1.0, 1.0
    assert sam(x, y) == pytest.approx(45.0)
    tilted = np.dstack([np.ones((4, 4)), np.full((4, 4), 1e-7)])
    assert sam(x, tilted) == pytest.approx(np.degrees(1e-7), rel=1e-6)  # tiny angles survive


def test_ergas_by_hand():
    reference = np.dstack([np.full((8, 8), 0.2), np.full((8, 8), 0.4)])
    test = reference + np.array([0.02, 0.0])  # 10% error in one of two bands
    assert ergas(reference, test, 4) == pytest.approx(100 / 4 * np.sqrt(0.1**2 / 2))


def test_q_index_matches_its_definition(rng):
    x = rng.random((96, 80)) + 1
    y = 0.7 * x + 0.2 * rng.random(x.shape)
    values = []
    for r in range(0, 96 - 16 + 1, 8):
        for c in range(0, 80 - 16 + 1, 8):
            a, b = x[r : r + 16, c : c + 16], y[r : r + 16, c : c + 16]
            cov = ((a - a.mean()) * (b - b.mean())).mean()
            top = 4 * cov * a.mean() * b.mean()
            values.append(top / ((a.var() + b.var()) * (a.mean() ** 2 + b.mean() ** 2)))
    assert q_index(x, y, 16) == pytest.approx(np.mean(values), rel=1e-10)
    assert q_index(np.ones((32, 32)), np.ones((32, 32)), 16) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        q_index(x, y, 15)


def test_interpolated_ms_fools_qnr_but_not_the_detail(image):
    """Why QNR is never read alone."""
    geometry = Geometry(4, (0.0, 0.0), 2.0)
    pan, ms = image.mean(axis=2), degrade_to_ms(image, geometry)
    plain = evaluate_full(pan, ms, pansharpen(pan, ms, geometry, "Interpolated MS"), geometry)
    sharp = evaluate_full(pan, ms, pansharpen(pan, ms, geometry), geometry)
    assert plain["D_lambda"] < sharp["D_lambda"]
    assert sharp["detail"] > plain["detail"] + 0.5
    assert sharp["QNR"] == pytest.approx(qnr(sharp["D_lambda"], sharp["D_s"]))


def test_distortions_vanish_when_relations_are_kept(image):
    """The same image at both scales (every MS pixel repeated): nothing changed."""
    large = image.repeat(2, axis=0).repeat(2, axis=1)
    assert d_lambda(image, large, 2) == pytest.approx(0, abs=1e-9)
    pan = image.mean(axis=2)
    wide = pan.repeat(2, axis=0).repeat(2, axis=1)
    assert d_s(image, large, wide, pan, 2) == pytest.approx(0, abs=1e-9)


def test_validation(image):
    with pytest.raises(ValueError):
        sam(image[:, :, 0], image[:, :, 0])
    with pytest.raises(ValueError):
        ergas(np.zeros_like(image), image, 4)
    with pytest.raises(ValueError):
        d_lambda(image[:, :, :1], image[:, :, :1], 2)
