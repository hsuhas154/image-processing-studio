import numpy as np
import pytest
from scipy import ndimage as ndi

from ipstudio.features.matching import apply, estimate, match_descriptors, ransac
from ipstudio.features.sift import (
    difference_of_gaussians,
    gaussian_scale_space,
    orientation_histogram,
    scale_space_extrema,
    sift,
    to_uint8,
)
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def texture(rng):
    parts = [gaussian_blur(rng.normal(size=(256, 256)), s) * a for s, a in ((1.5, 20), (5, 60))]
    return 500 + sum(parts)


def test_sift_matches_recover_a_rotation(texture):
    rotated = ndi.rotate(texture, 20, reshape=False, order=3, mode="reflect")
    a, b = sift(texture), sift(rotated)
    ia, ib = match_descriptors(a.descriptors, b.descriptors)
    fit = ransac(a.xy[ia], b.xy[ib], "similarity", threshold=1.5)
    linear = fit.matrix[:, :2]
    assert fit.count > 50 and fit.rms < 0.5
    assert np.degrees(np.arctan2(linear[1, 0], linear[0, 0])) == pytest.approx(-20.0, abs=0.2)
    assert np.sqrt(abs(np.linalg.det(linear))) == pytest.approx(1.0, abs=0.005)


def test_sift_takes_several_bands_and_stretches_to_8_bits(texture):
    bands = np.stack([texture, texture * 2 + 100, texture[::-1]], axis=2)
    assert len(sift(bands)) > 50
    stretched = to_uint8(texture)
    assert stretched.dtype == np.uint8 and stretched.min() == 0 and stretched.max() == 255


def test_scale_space_shapes_and_blob_scale():
    pyramid = gaussian_scale_space(np.zeros((128, 96)), octaves=3, scales=3)
    assert [len(o) for o in pyramid] == [6, 6, 6]
    assert [o[0].shape for o in pyramid] == [(128, 96), (64, 48), (32, 24)]
    dog = difference_of_gaussians(pyramid)
    assert dog[0].shape == (5, 128, 96)
    y, x = np.mgrid[0:96, 0:96]
    blob = np.exp(-((x - 48) ** 2 + (y - 48) ** 2) / (2 * 5.0**2))
    found = scale_space_extrema(difference_of_gaussians(gaussian_scale_space(blob)))
    centre = found[np.argmin(np.hypot(found[:, 0] - 48, found[:, 1] - 48))]
    assert centre[:2].tolist() == [48.0, 48.0]
    assert 5.0 / 1.35 < centre[2] < 5.0 * 1.35  # within one scale step of the blob's size


def test_orientation_histogram_points_up_the_slope():
    ramp = np.tile(np.arange(64.0), (64, 1))  # brighter to the right: 0 degrees
    assert orientation_histogram(ramp, 32, 32, 2.0).argmax() == 0
    down = ramp.T  # brighter downwards: with y up, 270 degrees
    assert orientation_histogram(down, 32, 32, 2.0).argmax() == 27


def test_matching_ratio_and_mutual_checks(rng):
    a = rng.normal(size=(200, 128))
    ia, ib = match_descriptors(a, a + rng.normal(scale=0.01, size=a.shape))
    assert len(ia) == 200 and np.all(ia == ib)
    offset = rng.normal(size=128) * 0.1
    twins = np.vstack([a[:1] + offset, a[:1] - offset])  # equally close candidates: ambiguous
    ia, _ = match_descriptors(a[:1], twins)
    assert len(ia) == 0
    assert len(match_descriptors(a[:0], a)[0]) == 0


@pytest.mark.parametrize("model", ["translation", "similarity", "affine"])
def test_ransac_recovers_a_transform_despite_outliers(rng, model):
    truth = {
        "translation": np.array([[1, 0, 7.5], [0, 1, -3.25]]),
        "similarity": np.array(
            [
                [0.9 * np.cos(0.3), -0.9 * np.sin(0.3), 12.0],
                [0.9 * np.sin(0.3), 0.9 * np.cos(0.3), -5.0],
            ]
        ),
        "affine": np.array([[1.1, 0.2, 3.0], [-0.1, 0.95, 8.0]]),
    }[model]
    src = rng.uniform(0, 500, size=(200, 2))
    dst = apply(truth, src)
    outliers = rng.random(200) < 0.4
    dst[outliers] = rng.uniform(0, 500, size=(outliers.sum(), 2))
    fit = ransac(src, dst, model, threshold=1.0, rng=1)
    np.testing.assert_allclose(fit.matrix, truth, atol=1e-8)
    assert np.array_equal(fit.inliers, ~outliers) and fit.rms < 1e-8


def test_estimate_and_ransac_validation(rng):
    src = rng.uniform(0, 10, size=(5, 2))
    np.testing.assert_allclose(estimate(src, src + np.array([2, 3]), "translation")[:, 2], [2, 3])
    with pytest.raises(ValueError, match="model"):
        estimate(src, src, "projective")
    with pytest.raises(ValueError, match="at least 3"):
        ransac(src[:2], src[:2], "affine")
