import cv2
import numpy as np
import pytest
import scipy.ndimage as ndi

from ipstudio.core.blocks import ArraySink, ArraySource, process_blocks
from ipstudio.frequency.highboost import LaplacianSharpening, enhance
from ipstudio.spatial import filters as F


@pytest.fixture
def image(rng):
    return rng.normal(100, 30, (120, 140))


def test_gaussian_matches_scipy_and_opencv(image):
    np.testing.assert_allclose(
        F.gaussian_blur(image, 2.3), ndi.gaussian_filter(image, 2.3, mode="reflect"), atol=1e-10
    )
    side = 2 * F.gaussian_radius(2.3) + 1
    expected = cv2.GaussianBlur(image, (side, side), 2.3, borderType=cv2.BORDER_REFLECT)
    np.testing.assert_allclose(F.gaussian_blur(image, 2.3), expected, atol=1e-10)
    kernel = F.gaussian_kernel(1.5)
    assert kernel.sum() == pytest.approx(1.0) and kernel.shape == (13, 13)


def test_box_median_and_laplacian(image):
    np.testing.assert_allclose(
        F.box_blur(image, 5), cv2.blur(image, (5, 5), borderType=cv2.BORDER_REFLECT), atol=1e-10
    )
    np.testing.assert_array_equal(
        F.median_filter(image, 5), ndi.median_filter(image, 5, mode="reflect")
    )
    lap = cv2.Laplacian(image, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT)
    np.testing.assert_allclose(F.laplacian(image), lap, atol=1e-10)
    smooth = F.gaussian_blur(image, 4.0)
    noisy = smooth.copy()
    noisy[::7, ::5] = 1000.0  # sparse impulse ("salt") noise: at most one per 3 x 3 window
    cleaned = F.median_filter(noisy, 3)
    assert cleaned.max() <= smooth.max() + 1e-9  # no impulse survives
    assert F.box_blur(noisy, 3).max() > smooth.max() + 50  # a mean filter only spreads it
    with pytest.raises(ValueError):
        F.median_filter(image, 4)


def test_bilateral_matches_its_definition_and_opencv(rng):
    small = rng.normal(100, 30, (9, 11))
    out = F.bilateral_filter(small, 1.5, 20.0, radius=2)
    padded = np.pad(small, 2, mode="symmetric")
    y, x = 4, 5
    num = den = 0.0
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy * dy + dx * dx <= 4:
                q = padded[y + 2 + dy, x + 2 + dx]
                w = np.exp(-(dy * dy + dx * dx) / (2 * 1.5**2)) * np.exp(
                    -((q - small[y, x]) ** 2) / (2 * 400.0)
                )
                num, den = num + w * q, den + w
    assert out[y, x] == pytest.approx(num / den)
    u8 = np.clip(rng.normal(120, 40, (80, 90)), 0, 255).astype(np.uint8)
    ours = F.bilateral_filter(u8.astype(float), 3.0, 25.0, radius=6, mode="reflect")
    opencv = cv2.bilateralFilter(u8, 13, 25.0, 3.0, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(ours - opencv).max() <= 0.5 + 1e-9  # OpenCV rounds to 8 bits


def test_bilateral_keeps_edges(rng):
    step = np.where(np.arange(64)[None, :] < 32, 50.0, 200.0) + np.zeros((64, 64))
    noisy = step + rng.normal(0, 5, step.shape)
    gaussian = F.gaussian_blur(noisy, 3.0)
    bilateral = F.bilateral_filter(noisy, 3.0, 20.0)
    # Across the edge the Gaussian blurs the step; the bilateral keeps it.
    assert np.abs(bilateral[:, 30] - 50).mean() < 3 < np.abs(gaussian[:, 30] - 50).mean()
    assert bilateral[:, 5:25].std() < noisy[:, 5:25].std() / 2  # and flat areas are smoothed


def test_sharpening(image):
    assert np.allclose(F.highboost(image, 2.0, 1.0), image)  # A = 1 is the identity
    np.testing.assert_allclose(F.highboost(image, 2.0, 2.5), F.unsharp_mask(image, 2.0, 1.5))
    spatial = F.laplacian_sharpen(image, 0.7)
    frequency = enhance(image, LaplacianSharpening(0.7).transfer, pad=1)
    np.testing.assert_allclose(spatial, frequency, atol=1e-9)  # the 5-point stencil, both ways
    with pytest.raises(ValueError):
        F.highboost(image, 2.0, 0.5)


@pytest.mark.parametrize(
    "spec",
    [
        F.SpatialFilter("box", size=5),
        F.SpatialFilter("gaussian", sigma=1.7),
        F.SpatialFilter("median", size=3),
        F.SpatialFilter("bilateral", sigma=2.0, sigma_range=15.0),
        F.SpatialFilter("laplacian", amount=0.5),
        F.SpatialFilter("unsharp", sigma=1.5, amount=1.0),
        F.SpatialFilter("highboost", sigma=2.0, amount=2.0),
    ],
    ids=lambda s: s.kind,
)
def test_spatial_filters_blockwise(image, spec):
    sink = ArraySink(*image.shape)
    process_blocks(ArraySource(image), spec.operation(), sink, block_size=48)
    np.testing.assert_allclose(sink.result, spec.apply(image), atol=1e-9)
