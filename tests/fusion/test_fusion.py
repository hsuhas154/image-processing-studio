import numpy as np
import pytest

from ipstudio.evaluation.image_quality import psnr
from ipstudio.fusion.methods import METHODS, fuse
from ipstudio.fusion.pairs import multifocus_pair, region_mask
from ipstudio.fusion.pca_fusion import fuse_average, pca_weights
from ipstudio.fusion.wavelet_fusion import (
    fuse_atrous,
    fuse_dwt,
    selection_maps,
    shift_sensitivity,
)
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def scene(rng):
    """Texture at several scales, 12-bit-like values."""
    parts = [gaussian_blur(rng.normal(size=(192, 200)), s) * s for s in (0.7, 2.0, 6.0)]
    return 800 + 150 * sum(parts)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("bands", [None, 3])
def test_fusing_an_image_with_itself_returns_it(scene, name, bands):
    image = scene if bands is None else np.stack([scene * k for k in (1.0, 0.5, 2.0)], axis=2)
    np.testing.assert_allclose(fuse([image, image], name), image, rtol=1e-9)


def test_wavelet_fusion_beats_averaging_and_both_inputs(scene):
    pair = multifocus_pair(scene, blur=2.0)
    score = {name: psnr(pair.truth, fuse(pair.images, name)) for name in METHODS}
    inputs = max(psnr(pair.truth, image) for image in pair.images)
    assert score["average"] > inputs
    for name in METHODS[2:]:
        assert score[name] > score["average"] + 3, name
    assert score["a trous, energy"] > score["DWT, energy"]


def test_pca_weights(rng):
    a = rng.normal(0, 3, size=(64, 64))
    b = 0.5 * a + rng.normal(0, 0.1, size=a.shape)
    weights = pca_weights([a, b])
    vector = np.linalg.eigh(np.cov(a.ravel(), b.ravel()))[1][:, -1]
    np.testing.assert_allclose(weights, vector / vector.sum(), rtol=1e-6)  # the usual formula
    assert pca_weights([a, -a + 5]) == pytest.approx([0.5, 0.5])  # opposite images: no blow-up
    assert pca_weights([np.ones((8, 8))] * 3) == pytest.approx([1 / 3] * 3)


def test_selection_follows_the_sharp_region(scene):
    pair = multifocus_pair(scene, blur=2.0, layout="halves")
    finest = selection_maps(pair.images, rule="energy", window=5)[0]
    width = finest.shape[1]
    assert (finest[:, : width // 2 - 8] == 0).mean() > 0.97
    assert (finest[:, width // 2 + 8 :] == 1).mean() > 0.97


def test_all_bands_follow_one_choice(scene):
    """A band with its detail in the other image must not be taken from there alone."""
    soft = gaussian_blur(scene, 3.0)
    first = np.stack([scene, scene, soft], axis=2)
    second = np.stack([soft, soft, scene], axis=2)
    for choice in selection_maps([first, second], levels=2, rule="energy"):
        assert choice.ndim == 2 and (choice == 0).mean() > 0.95


def test_only_the_decimated_transform_depends_on_the_grid(scene):
    pair = multifocus_pair(scene, blur=2.0)
    atrous = shift_sensitivity(lambda i: fuse_atrous(i, levels=3), pair.images, margin=40)
    dwt = shift_sensitivity(lambda i: fuse_dwt(i, levels=3), pair.images, margin=40)
    assert atrous < 1e-9 < 0.5 < dwt


def test_odd_sizes_and_validation(scene):
    odd = scene[:151, :133]
    assert fuse_dwt([odd, odd]).shape == odd.shape
    with pytest.raises(ValueError):
        fuse_average([scene])
    with pytest.raises(ValueError):
        fuse_atrous([scene, scene[:-1]])
    with pytest.raises(ValueError):
        fuse_atrous([scene, scene], rule="best")
    with pytest.raises(ValueError):
        fuse_dwt([scene, scene], levels=20)


def test_multifocus_pair_is_complementary(scene):
    pair = multifocus_pair(scene, blur=2.0, feather=0)
    sharp = pair.mask == 1
    np.testing.assert_array_equal(pair.first[sharp], scene[sharp])
    np.testing.assert_array_equal(pair.second[~sharp], scene[~sharp])
    np.testing.assert_allclose(pair.first + pair.second, scene + gaussian_blur(scene, 2.0))
    assert region_mask((90, 120)).mean() == pytest.approx(0.5, abs=0.01)
    noisy = multifocus_pair(scene, blur=2.0, feather=0, noise=5.0)
    assert (noisy.first - pair.first).std() == pytest.approx(5.0, rel=0.05)
    with pytest.raises(ValueError):
        region_mask((32, 32), "stripes")


def test_methods_by_name_apply_their_settings(scene):
    pair = multifocus_pair(scene, blur=2.0)
    by_name = fuse(pair.images, "a trous, energy", levels=2, window=7)
    np.testing.assert_array_equal(by_name, fuse_atrous(pair.images, levels=2, window=7))
    default = fuse(pair.images, "DWT, energy")
    np.testing.assert_array_equal(default, fuse_dwt(pair.images, levels=4, window=3))
    with pytest.raises(ValueError):
        fuse(pair.images, "best")
