import numpy as np
import pytest

from ipstudio.evaluation.image_quality import psnr
from ipstudio.restoration.degradation import (
    Blur,
    defocus_psf,
    degrade,
    gaussian_psf,
    motion_psf,
    noise_sigma_for_bsnr,
)
from ipstudio.restoration.inverse_filter import inverse_filter
from ipstudio.restoration.noise import power_law_spectrum, spectral_noise_sigma
from ipstudio.restoration.wiener import (
    constrained_least_squares,
    laplacian_otf,
    wiener_filter,
    wiener_transfer,
)
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def scene(rng):
    """Power-law-like texture: several scales of smoothed noise."""
    parts = [
        gaussian_blur(rng.normal(size=(160, 192)), s) * a for s, a in ((1, 15), (3, 60), (10, 300))
    ]
    return 800 + sum(parts)


def _noisy(scene, blur, bsnr, rng, boundary="wrap"):
    clean = degrade(scene, blur.psf, boundary=boundary)
    sigma = noise_sigma_for_bsnr(clean, bsnr)
    return clean + rng.normal(0, sigma, clean.shape), sigma


BLURS = [Blur(psf=gaussian_psf(1.5)), Blur(psf=motion_psf(9, 30)), Blur(psf=defocus_psf(3))]


def test_wiener_tends_to_the_inverse_as_k_falls(scene):
    blur = BLURS[0]
    clean = degrade(scene, blur.psf)
    inverse = inverse_filter(clean, blur, pad=0)
    np.testing.assert_allclose(wiener_filter(clean, blur, k=0.0, pad=0), inverse, atol=1e-9)
    np.testing.assert_allclose(inverse, scene, atol=1e-6 * np.ptp(scene))  # noiseless: exact
    errors = [
        np.abs(wiener_filter(clean, blur, k=k, pad=0) - scene).max() for k in (1e-2, 1e-6, 1e-10)
    ]
    assert errors[0] > errors[1] > errors[2]


def test_wiener_transfer_rules():
    otf = np.array([[1.0, 0.5], [0.0, -0.25]])
    np.testing.assert_allclose(wiener_transfer(otf, 0.0), [[1.0, 2.0], [0.0, -4.0]])
    np.testing.assert_allclose(wiener_transfer(otf, 0.25)[0, 1], 0.5 / 0.5)
    with pytest.raises(ValueError):
        wiener_transfer(otf, -1.0)


@pytest.mark.parametrize("blur", BLURS, ids=["gaussian", "motion", "defocus"])
def test_restorations_improve_on_the_degraded_image_and_rank_as_expected(scene, rng, blur):
    noisy, sigma = _noisy(scene, blur, 30.0, rng)
    span = float(np.ptp(scene))
    degraded = psnr(scene, noisy, span)
    oracle_spectrum = np.abs(np.fft.fft2(scene)) ** 2 / scene.size
    oracle = psnr(
        scene,
        wiener_filter(noisy, blur, signal_spectrum=oracle_spectrum, noise_sigma=sigma, pad=0),
        span,
    )
    best_k = max(
        psnr(scene, wiener_filter(noisy, blur, k=k, pad=0), span)
        for k in np.geomspace(1e-5, 1.0, 16)
    )
    automatic = psnr(scene, wiener_filter(noisy, blur, pad=0), span)
    cls = psnr(scene, constrained_least_squares(noisy, blur, pad=0).image, span)
    assert oracle >= best_k - 0.05  # the true spectrum is the best possible ratio
    assert automatic > degraded + 2 and cls > degraded + 2  # Wiener improves on the input
    assert automatic > best_k - 1.0  # nothing tuned, within 1 dB of the best constant K


def test_noise_and_signal_spectrum_from_a_non_periodic_image(scene, rng):
    blur = BLURS[0]
    for bsnr in (40.0, 25.0):
        noisy, sigma = _noisy(scene, blur, bsnr, rng, boundary="symmetric")
        assert spectral_noise_sigma(noisy, blur) == pytest.approx(sigma, rel=0.05)
    law = power_law_spectrum(noisy, blur, sigma)
    assert 1.0 <= law.exponent <= 4.0 and law.amplitude > 0


def test_cls_meets_the_noise_constraint(scene, rng):
    blur = BLURS[1]
    noisy, sigma = _noisy(scene, blur, 30.0, rng)
    result = constrained_least_squares(noisy, blur, noise_sigma=sigma, pad=0)
    reblurred = degrade(result.image, blur.psf)
    residual = np.mean((noisy - reblurred) ** 2)
    assert residual == pytest.approx(sigma**2, rel=0.02)
    tiny = constrained_least_squares(
        degrade(scene, blur.psf), blur, gamma=1e-14, noise_sigma=1.0, pad=0
    )
    np.testing.assert_allclose(tiny.image, scene, atol=1e-3 * np.ptp(scene))  # gamma -> 0: inverse


def test_laplacian_otf_matches_its_kernel():
    kernel = np.zeros((16, 16))
    kernel[0, 0], kernel[0, 1], kernel[1, 0], kernel[0, -1], kernel[-1, 0] = -4, 1, 1, 1, 1
    np.testing.assert_allclose(laplacian_otf((16, 16)), np.fft.fft2(kernel).real, atol=1e-12)
    np.testing.assert_allclose(laplacian_otf((16, 16), half=True), laplacian_otf((16, 16))[:, :9])


def test_spectrum_array_needs_the_unpadded_grid(scene):
    with pytest.raises(ValueError, match="pad=0"):
        wiener_filter(scene, BLURS[0], signal_spectrum=np.ones(scene.shape), noise_sigma=1.0)


def test_patch_noise_estimate_and_mild_blur_fallback(scene, rng):
    from ipstudio.restoration.noise import patch_noise_sigma

    blur = Blur.from_mtf(0.15)  # a sensor's own blur: no frequency is noise-only
    clean = np.real(np.fft.ifft2(np.fft.fft2(scene) * blur.otf(scene.shape)))
    for sigma in (2.0, 8.0):
        noisy = clean + rng.normal(0, sigma, clean.shape)
        assert patch_noise_sigma(noisy) == pytest.approx(sigma, rel=0.1)
        assert spectral_noise_sigma(noisy, blur) == pytest.approx(sigma, rel=0.1)  # falls back
    restored = wiener_filter(noisy, blur, pad=0)  # automatic Wiener works under mild blur too
    span = float(np.ptp(scene))
    assert psnr(scene, restored, span) > psnr(scene, noisy, span)
