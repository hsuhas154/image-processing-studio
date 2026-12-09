import numpy as np
import pytest
from skimage.metrics import structural_similarity

from ipstudio.evaluation.image_quality import (
    edge_preservation_index,
    entropy,
    mse,
    psnr,
    resolve_data_range,
    rmse,
    ssim,
)
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def scene(rng):
    """A textured 12-bit-like scene stored in 16 bits (as satellite tiles are)."""
    smooth = gaussian_blur(rng.normal(size=(128, 128)), 3.0)
    return (2000 + 800 * smooth / np.abs(smooth).max() + rng.normal(size=(128, 128)) * 40).astype(
        np.uint16
    )


def test_identical_images(scene):
    assert mse(scene, scene) == 0.0 and rmse(scene, scene) == 0.0
    assert psnr(scene, scene) == float("inf")
    assert ssim(scene, scene) == pytest.approx(1.0, abs=1e-12)
    assert edge_preservation_index(scene, scene) == pytest.approx(1.0, abs=1e-12)


def test_psnr_from_a_known_error():
    reference = np.zeros((32, 32))
    reference[0, 0] = 1000.0  # data range 1000
    test = reference + 10.0  # MSE 100
    assert rmse(reference, test) == pytest.approx(10.0)
    assert psnr(reference, test) == pytest.approx(10 * np.log10(1000.0**2 / 100.0))
    assert psnr(reference, test, data_range=4095) == pytest.approx(10 * np.log10(4095.0**2 / 100.0))


def test_data_range_is_never_the_16_bit_maximum(scene):
    assert resolve_data_range(scene.astype(np.uint8)).value == 255.0
    resolved = resolve_data_range(scene)
    assert resolved.source == "reference span"
    assert resolved.value == float(np.ptp(scene)) < 4096
    assert resolve_data_range(scene, 4095).source == "given"
    with pytest.raises(ValueError, match="constant"):
        resolve_data_range(np.full((8, 8), 7, dtype=np.uint16))
    with pytest.raises(ValueError, match="positive"):
        resolve_data_range(scene, 0)


@pytest.mark.parametrize("distortion", ["noise", "blur", "brighter"])
def test_ssim_matches_scikit_image(scene, rng, distortion):
    ref = scene.astype(np.float64)
    if distortion == "noise":
        test = ref + rng.normal(size=ref.shape) * 80
    elif distortion == "blur":
        test = gaussian_blur(ref, 2.0)
    else:
        test = ref * 1.1 + 50
    span = float(np.ptp(ref))
    expected = structural_similarity(
        ref,
        test,
        data_range=span,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    assert ssim(ref, test) == pytest.approx(expected, abs=1e-3)
    assert ssim(ref, test) == pytest.approx(expected, abs=1e-10)  # same definition, exactly


def test_ssim_averages_bands(scene, rng):
    ref = np.stack([scene, scene // 2 + 100, scene // 3 + 7], axis=2).astype(np.float64)
    test = ref + rng.normal(size=ref.shape) * 60
    span = float(np.ptp(ref))
    expected = structural_similarity(
        ref,
        test,
        data_range=span,
        channel_axis=2,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    assert ssim(ref, test) == pytest.approx(expected, abs=1e-10)


def test_metrics_order_worse_images_lower(scene, rng):
    ref = scene.astype(np.float64)
    mild, strong = gaussian_blur(ref, 1.0), gaussian_blur(ref, 3.0)
    assert psnr(ref, mild) > psnr(ref, strong)
    assert ssim(ref, mild) > ssim(ref, strong)
    assert 1.0 > edge_preservation_index(ref, mild) > edge_preservation_index(ref, strong)
    noisy = ref + rng.normal(size=ref.shape) * 100
    assert edge_preservation_index(ref, noisy) < 0.9


def test_edge_preservation_ignores_contrast_changes(scene):
    ref = scene.astype(np.float64)
    assert edge_preservation_index(ref, 2.0 * ref + 300) == pytest.approx(1.0, abs=1e-12)


def test_entropy():
    levels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert entropy(levels) == pytest.approx(8.0)
    assert entropy(np.full((10, 10), 3, dtype=np.uint16)) == 0.0
    halves = np.repeat([0.0, 1.0], 50).reshape(10, 10)
    assert entropy(halves) == pytest.approx(1.0)


def test_shape_and_size_checks(scene):
    with pytest.raises(ValueError):
        mse(scene, scene[:-1])
    with pytest.raises(ValueError, match="larger"):
        ssim(scene[:8, :8], scene[:8, :8])
