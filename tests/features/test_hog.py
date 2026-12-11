import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.feature import hog as skimage_hog

from ipstudio.features.hog import cell_histograms, hog, hog_image, normalize_blocks
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def texture(rng):
    return gaussian_blur(rng.normal(size=(96, 112)), 1.5) * 50 + 300


def test_matches_scikit_image_single_and_multi_band(texture, rng):
    ours = hog(texture, interpolate=False)
    reference = skimage_hog(texture, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(3, 3))
    np.testing.assert_allclose(ours, reference, atol=1e-6)
    bands = np.stack([texture, texture[::-1], rng.normal(size=texture.shape)], axis=2)
    np.testing.assert_allclose(
        hog(bands, interpolate=False), skimage_hog(bands, channel_axis=2), atol=1e-6
    )


def test_a_straight_edge_votes_for_its_gradient_direction():
    image = np.zeros((32, 32))
    image[:, 16:] = 1.0  # vertical edge: horizontal gradient, orientation 0 degrees
    histograms = cell_histograms(image, interpolate=False)
    assert histograms[:, 1:3].argmax(axis=-1).tolist() == [[0, 0]] * 4
    rotated = ndi.rotate(image, 40, reshape=False, order=1, mode="nearest")
    interpolated = cell_histograms(rotated)[1:3, 1:3].sum(axis=(0, 1))
    # Rows run downwards, so the rotated edge's gradient points at 140 degrees: between the bin
    # centres at 130 and 150, which share its votes almost equally.
    assert set(np.argsort(interpolated)[-2:]) == {6, 7}
    assert interpolated[6:8].min() > 0.6 * interpolated[6:8].max()


def test_blocks_are_unit_l2_hys_vectors(texture):
    blocks = normalize_blocks(cell_histograms(texture), 3)
    norms = np.sqrt((blocks**2).sum(axis=(2, 3, 4)))
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)
    assert blocks.max() <= 0.2 / 0.2 + 1e-9
    contrast = hog(3.0 * texture + 50.0)
    np.testing.assert_allclose(contrast, hog(texture), atol=1e-6)  # contrast invariant


def test_validation_and_visualisation(texture):
    with pytest.raises(ValueError, match="cell"):
        cell_histograms(texture[:4, :4])
    with pytest.raises(ValueError, match="block"):
        normalize_blocks(cell_histograms(texture[:16, :16]), 3)
    picture = hog_image(cell_histograms(texture))
    assert picture.shape == (96, 112) and picture.max() > 0
