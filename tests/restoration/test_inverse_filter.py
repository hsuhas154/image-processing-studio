import numpy as np
import pytest

from ipstudio.evaluation.image_quality import psnr
from ipstudio.frequency.fft_engine import radial_frequency
from ipstudio.restoration.degradation import (
    Blur,
    defocus_psf,
    degrade,
    gaussian_otf,
    gaussian_psf,
    gaussian_sigma_for_mtf,
    motion_psf,
    noise_sigma_for_bsnr,
)
from ipstudio.restoration.inverse_filter import inverse_filter, inverse_transfer
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def scene(rng):
    """A textured, non-periodic scene (fine and coarse structure)."""
    fine = gaussian_blur(rng.normal(size=(96, 128)), 1.0) * 20
    coarse = gaussian_blur(rng.normal(size=(96, 128)), 8.0) * 300
    return 500 + fine + coarse


def _blurred(scene, blur):
    """Circular blur, the model the inverse inverts exactly."""
    return np.real(np.fft.ifft2(np.fft.fft2(scene) * blur.otf(scene.shape)))


@pytest.mark.parametrize(
    "blur",
    [Blur(psf=gaussian_psf(1.5)), Blur(sigma=1.2), Blur(psf=motion_psf(9, 30))],
    ids=["gaussian-psf", "gaussian-otf", "motion"],
)
def test_noiseless_blur_is_inverted_exactly(scene, blur):
    restored = inverse_filter(_blurred(scene, blur), blur, pad=0)
    assert np.abs(restored - scene).max() < 1e-6 * np.ptp(scene)


def test_degrade_and_otf_agree(scene):
    blur = Blur(psf=motion_psf(7, 20))
    np.testing.assert_allclose(degrade(scene, blur.psf), _blurred(scene, blur), atol=1e-9)


def test_thresholded_inverse_recovers_exactly_the_usable_frequencies(scene):
    blur = Blur(psf=defocus_psf(4))  # an OTF with rings of near-zeros
    otf = blur.otf(scene.shape)
    keep = np.abs(otf) > 0.05
    expected = np.real(np.fft.ifft2(np.fft.fft2(scene) * keep))
    restored = inverse_filter(_blurred(scene, blur), blur, threshold=0.05, pad=0)
    np.testing.assert_allclose(restored, expected, atol=1e-9)


def test_noise_explodes_without_a_threshold_and_a_threshold_has_an_optimum(scene, rng):
    blur = Blur(psf=gaussian_psf(1.5))
    clean = _blurred(scene, blur)
    noisy = clean + rng.normal(0, noise_sigma_for_bsnr(clean, 40.0), clean.shape)
    span = float(np.ptp(scene))
    degraded = psnr(scene, noisy, span)
    assert psnr(scene, inverse_filter(noisy, blur, pad=0), span) < degraded - 20
    scores = {
        t: psnr(scene, inverse_filter(noisy, blur, threshold=t, pad=0), span)
        for t in (0.001, 0.01, 0.05, 0.1, 0.3, 0.6)
    }
    best = max(scores, key=scores.get)
    assert scores[best] > degraded  # a good threshold does restore
    assert 0.001 < best < 0.6  # too small lets noise through, too large discards signal


def test_radial_limit_rolls_off_high_frequencies(scene, rng):
    blur = Blur(sigma=1.2)
    clean = _blurred(scene, blur)
    noisy = clean + rng.normal(0, noise_sigma_for_bsnr(clean, 40.0), clean.shape)
    span = float(np.ptp(scene))
    limited = psnr(scene, inverse_filter(noisy, blur, threshold=1e-3, cutoff=0.25, pad=0), span)
    unlimited = psnr(scene, inverse_filter(noisy, blur, threshold=1e-3, pad=0), span)
    assert limited > unlimited + 10


def test_inverse_transfer_rules():
    otf = np.array([[1.0, 0.5], [1e-15, -0.25]])
    np.testing.assert_allclose(inverse_transfer(otf), [[1.0, 2.0], [0.0, -4.0]])
    np.testing.assert_allclose(inverse_transfer(otf, threshold=0.3), [[1.0, 2.0], [0.0, 0.0]])
    distance = np.array([[0.0, 0.1], [0.2, 0.3]])
    limited = inverse_transfer(otf, cutoff=0.1, order=1, distance=distance)
    np.testing.assert_allclose(limited[0], [1.0, 1.0])  # 2 x Butterworth(D0) = 2 x 0.5
    with pytest.raises(ValueError, match="distance"):
        inverse_transfer(otf, cutoff=0.1)
    with pytest.raises(ValueError):
        inverse_transfer(otf, threshold=-1)


def test_padding_limits_border_errors_on_a_real_scene(scene):
    blur = Blur(psf=gaussian_psf(2.0))
    blurred = degrade(scene, blur.psf, boundary="symmetric")  # not periodic: no wrap model
    border = np.ones(scene.shape, dtype=bool)
    border[8:-8, 8:-8] = False

    def border_error(pad):
        restored = inverse_filter(blurred, blur, threshold=0.05, pad=pad)
        return np.sqrt(np.mean((restored - scene)[border] ** 2))

    assert border_error(blur.reach) < 0.5 * border_error(0)


def test_blur_description(scene):
    with pytest.raises(ValueError, match="exactly one"):
        Blur()
    with pytest.raises(ValueError, match="exactly one"):
        Blur(psf=gaussian_psf(1.0), sigma=1.0)
    sensor = Blur.from_mtf(0.27)
    assert sensor.sigma == pytest.approx(gaussian_sigma_for_mtf(0.27))
    assert sensor.otf((64, 64))[0, 32] == pytest.approx(0.27)  # exact at Nyquist
    np.testing.assert_allclose(sensor.otf((64, 64)), gaussian_otf((64, 64), sensor.sigma))
    full, half = sensor.otf((48, 64)), sensor.otf((48, 64), half=True)
    np.testing.assert_allclose(half, full[:, :33])
    kernel = Blur(psf=defocus_psf(3))
    assert kernel.reach == 3 and np.isrealobj(kernel.otf((32, 32)))
    assert Blur(sigma=1.5).reach == 6
    assert radial_frequency((48, 64), half=True).shape == half.shape
