import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.feature import canny as skimage_canny

from ipstudio.features.edges import (
    OPERATORS,
    canny,
    gradient,
    laplacian_of_gaussian,
    zero_crossings,
)
from ipstudio.spatial.convolution import correlate
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def texture(rng):
    return gaussian_blur(rng.normal(size=(160, 192)), 2.0) * 100 + 500


def _step(width=64, column=30, blur=1.0):
    image = np.zeros((48, width))
    image[:, column:] = 100.0
    return gaussian_blur(image, blur)


@pytest.mark.parametrize(
    ("name", "reference", "scale"), [("sobel", ndi.sobel, 8), ("prewitt", ndi.prewitt, 6)]
)
def test_operators_match_scipy(texture, name, reference, scale):
    gx = correlate(texture, OPERATORS[name], mode="symmetric")
    np.testing.assert_allclose(gx * scale, reference(texture, axis=1, mode="reflect"), atol=1e-9)


def test_gradient_direction_points_uphill():
    y, x = np.mgrid[0:32, 0:32].astype(float)
    _, along_x = gradient(3.0 * x)
    _, along_y = gradient(2.0 * y)
    assert np.allclose(along_x[5:-5, 5:-5], 0.0)
    assert np.allclose(along_y[5:-5, 5:-5], np.pi / 2)
    with pytest.raises(ValueError, match="operator"):
        gradient(x, "roberts")


def test_multiband_gradient_keeps_edges_that_averaging_cancels():
    step = _step()
    bands = np.stack(
        [step, 100.0 - step], axis=2
    )  # bright-to-dark in one band, the reverse in the other
    averaged, _ = gradient(bands.mean(axis=2))
    combined, direction = gradient(bands)
    assert averaged.max() < 1e-9  # the mean is flat: the edge has vanished
    assert combined[:, 30].mean() > 0.1 and np.allclose(np.abs(direction[5:-5, 26:34]) % np.pi, 0.0)
    single, _ = gradient(step)
    one_band, _ = gradient(step[:, :, None])
    np.testing.assert_allclose(one_band, single)  # one band: the ordinary gradient


def test_log_matches_scipy_and_crosses_zero_at_a_step(texture):
    np.testing.assert_allclose(
        laplacian_of_gaussian(texture, 2.0),
        ndi.gaussian_laplace(texture, 2.0, mode="reflect"),
        atol=1e-9,
    )
    crossings = zero_crossings(laplacian_of_gaussian(_step(), 2.0), threshold=0.05)
    columns = np.unique(np.nonzero(crossings[5:-5])[1])
    assert set(columns) <= {29, 30}


def test_canny_draws_a_one_pixel_line_on_a_step():
    edges = canny(_step(), sigma=1.0, low=0.5, high=0.9)
    rows = edges[4:-4]
    assert np.all(rows.sum(axis=1) == 1)  # exactly one pixel per row
    assert set(np.nonzero(rows)[1]) <= {29, 30}


def test_canny_agrees_with_scikit_image(texture):
    ours = canny(texture, 1.5, 0.7, 0.9)
    reference = skimage_canny(
        texture, sigma=1.5, low_threshold=0.7, high_threshold=0.9, use_quantiles=True
    )
    near = ndi.binary_dilation(reference, np.ones((3, 3)))
    assert (ours & near).sum() / ours.sum() > 0.98  # same edges, at most one pixel apart
    assert 0.9 < ours.sum() / reference.sum() < 1.1


def test_canny_on_several_bands_and_validation():
    step = _step()
    edges = canny(np.stack([step, 100.0 - step], axis=2), 1.0, 0.5, 0.9)
    assert edges[4:-4].sum(axis=1).min() >= 1  # the opposite-contrast edge is found
    with pytest.raises(ValueError):
        canny(step, low=0.9, high=0.5)
    with pytest.raises(ValueError):
        canny(step, low=0.5, high=2.0)
