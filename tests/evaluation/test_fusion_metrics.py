import numpy as np
import pytest

from ipstudio.evaluation.fusion_metrics import (
    edge_transfer,
    information_transfer,
    mutual_information,
)
from ipstudio.fusion.pairs import multifocus_pair
from ipstudio.fusion.pca_fusion import fuse_average
from ipstudio.fusion.wavelet_fusion import fuse_atrous
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def scene(rng):
    return 800 + 400 * gaussian_blur(rng.normal(size=(160, 160)), 1.0)


def test_a_perfect_copy_scores_the_published_maximum(scene):
    best = 0.9994 / (1 + np.exp(-7.5)) * 0.9879 / (1 + np.exp(-4.4))
    assert edge_transfer([scene, scene], scene) == pytest.approx(best, rel=1e-9)
    assert edge_transfer([scene, scene], 3000 - scene) == pytest.approx(best, rel=1e-9)  # unsigned


def test_edge_transfer_ranks_fusion_results(scene):
    pair = multifocus_pair(scene, blur=2.0)
    ranks = [
        edge_transfer(pair.images, f)
        for f in (gaussian_blur(scene, 4.0), fuse_average(pair.images), fuse_atrous(pair.images))
    ]
    assert ranks[0] < ranks[1] < ranks[2]


def test_mutual_information_matches_scikit_learn(rng):
    mutual_info_score = pytest.importorskip("sklearn.metrics").mutual_info_score
    a = rng.integers(0, 16, size=(90, 90)).astype(float)
    b = np.where(rng.random(a.shape) < 0.5, a, rng.integers(0, 16, size=a.shape))
    expected = mutual_info_score(a.ravel().astype(int), b.ravel().astype(int)) / np.log(2)
    assert mutual_information(a, b, bins=16) == pytest.approx(expected, rel=1e-9)


def test_information_limits(scene, rng):
    assert information_transfer([scene, scene], scene) == pytest.approx(2.0)
    unrelated = rng.normal(size=(512, 512))
    assert mutual_information(unrelated, rng.normal(size=(512, 512))) < 0.02
    colour = np.stack([scene, scene**2], axis=2)
    assert information_transfer([colour, colour], colour) == pytest.approx(2.0)


def test_validation(scene):
    with pytest.raises(ValueError):
        edge_transfer([np.ones((16, 16))] * 2, np.ones((16, 16)))
    with pytest.raises(ValueError):
        information_transfer([scene, scene], scene[:-2])
