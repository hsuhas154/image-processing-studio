import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.feature import corner_harris, corner_shi_tomasi

from ipstudio.features.corners import (
    corner_peaks,
    harris,
    harris_response,
    shi_tomasi,
    shi_tomasi_response,
)
from ipstudio.spatial.filters import gaussian_blur

INNER = (slice(10, -10), slice(10, -10))


@pytest.fixture
def texture(rng):
    return gaussian_blur(rng.normal(size=(128, 160)), 1.5) * 100 + 400


def _square(size=48, low=12, high=36):
    image = np.zeros((size, size))
    image[low:high, low:high] = 100.0
    return image


def test_responses_match_scikit_image(texture):
    # scikit-image uses unscaled Sobel kernels (8 times ours): the tensor scales by 64.
    np.testing.assert_allclose(
        (harris_response(texture, 1.0, 0.05) * 64**2)[INNER],
        corner_harris(texture, method="k", k=0.05, sigma=1.0)[INNER],
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        (shi_tomasi_response(texture, 1.0) * 64)[INNER],
        corner_shi_tomasi(texture, sigma=1.0)[INNER],
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize("detector", [harris, shi_tomasi])
def test_square_gives_its_four_corners_and_nothing_on_its_edges(detector):
    corners = detector(_square(), min_distance=3)
    expected = {(12, 12), (12, 35), (35, 12), (35, 35)}
    assert len(corners) == 4
    for r, c in corners:
        assert min(abs(r - er) + abs(c - ec) for er, ec in expected) <= 2


def test_harris_is_negative_along_an_edge():
    response = harris_response(_square(), 1.0)
    assert response[24, 12] < 0 and response[12, 24] < 0  # edge midpoints
    assert response[12, 12] > 0  # a corner


def test_rotated_square_corners_are_found():
    image = ndi.rotate(_square(80, 25, 55), 30, reshape=False, order=1)
    corners = harris(image, min_distance=5, threshold_rel=0.1)
    assert len(corners) == 4


def test_several_bands_find_a_corner_of_opposite_contrast():
    square = _square()
    bands = np.stack([square, 100.0 - square], axis=2)
    assert len(harris(bands, min_distance=3)) == 4


def test_peaks_are_ordered_spaced_and_limited(texture):
    response = harris_response(texture, 1.0)
    peaks = corner_peaks(response, min_distance=4, threshold_rel=0.01)
    strengths = response[peaks[:, 0], peaks[:, 1]]
    assert np.all(np.diff(strengths) <= 0)  # strongest first
    gaps = np.abs(peaks[:, None, :] - peaks[None, :, :]).max(axis=2)
    np.fill_diagonal(gaps, 99)
    assert gaps.min() > 4  # no two within min_distance
    assert len(corner_peaks(response, min_distance=4, max_corners=10)) == 10
    assert np.all(peaks >= 4) and np.all(peaks[:, 0] < texture.shape[0] - 4)
