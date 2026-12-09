import numpy as np
import pytest

from ipstudio.restoration.degradation import (
    add_gaussian_noise,
    add_poisson_noise,
    add_salt_pepper,
    add_stripes,
    defocus_psf,
    degrade,
    gaussian_otf,
    gaussian_psf,
    gaussian_sigma_for_mtf,
    motion_psf,
    mtf_at,
    noise_sigma_for_bsnr,
    psf_to_otf,
)
from ipstudio.spatial.convolution import convolve


@pytest.fixture
def scene(rng):
    return rng.normal(size=(64, 96)).cumsum(axis=0).cumsum(axis=1)


@pytest.mark.parametrize("psf", [gaussian_psf(1.5), motion_psf(7, 30), defocus_psf(3.5)])
def test_psfs_are_normalized_odd_and_non_negative(psf):
    assert psf.shape[0] % 2 == 1 and psf.shape[1] % 2 == 1
    assert psf.sum() == pytest.approx(1.0) and psf.min() >= 0


@pytest.mark.parametrize("gain", [0.15, 0.27, 0.31])
def test_gaussian_mtf_at_nyquist(gain):
    sigma = gaussian_sigma_for_mtf(gain)
    otf = gaussian_otf((64, 64), sigma)
    assert otf[0, 32] == pytest.approx(gain)  # (fu, fv) = (0.5, 0): exact in frequency
    # On a grid four times finer (Wald's protocol) the sampled kernel is exact too...
    wide = gaussian_psf(gaussian_sigma_for_mtf(gain, 4))
    assert mtf_at(wide, 0.125) == pytest.approx(gain, abs=1e-4)
    # ...but on the sensor's own grid the narrow kernel aliases and keeps far more.
    assert mtf_at(gaussian_psf(sigma), 0.5) > 1.5 * gain


def test_sigma_for_mtf_validation():
    with pytest.raises(ValueError):
        gaussian_sigma_for_mtf(1.0)
    with pytest.raises(ValueError):
        gaussian_sigma_for_mtf(0.2, 0)


def test_motion_psf_direction_and_length():
    horizontal = motion_psf(9, 0)
    assert np.count_nonzero(horizontal.sum(axis=1)) == 1  # one row
    vertical = motion_psf(9, 90)
    assert np.count_nonzero(vertical.sum(axis=0)) == 1  # one column
    psf = motion_psf(9, 30)
    r = psf.shape[0] // 2
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    along = x * np.cos(np.pi / 6) - y * np.sin(np.pi / 6)  # rows grow downwards
    across = x * np.sin(np.pi / 6) + y * np.cos(np.pi / 6)
    assert (psf * along**2).sum() == pytest.approx(81 / 12, rel=0.05)  # uniform on [-L/2, L/2]
    assert (psf * across**2).sum() < 0.2
    np.testing.assert_allclose(motion_psf(0), [[0, 0, 0], [0, 1, 0], [0, 0, 0]])


def test_defocus_otf_has_its_first_zero_where_the_bessel_function_does():
    radius = 5.0
    psf = defocus_psf(radius)
    frequencies = np.linspace(0.05, 0.2, 301)
    first_minimum = frequencies[np.argmin([mtf_at(psf, f) for f in frequencies])]
    assert first_minimum == pytest.approx(3.8317 / (2 * np.pi * radius), abs=0.003)
    assert psf.sum() == pytest.approx(1.0)


def test_otf_product_is_circular_convolution(scene):
    psf = motion_psf(6, 20)
    otf = psf_to_otf(psf, scene.shape)
    assert otf[0, 0] == pytest.approx(1.0)
    through_fourier = np.real(np.fft.ifft2(otf * np.fft.fft2(scene)))
    np.testing.assert_allclose(through_fourier, convolve(scene, psf, mode="wrap"), atol=1e-9)
    symmetric = psf_to_otf(defocus_psf(3), scene.shape)
    assert np.abs(symmetric.imag).max() < 1e-12  # an even PSF has a real OTF
    with pytest.raises(ValueError):
        psf_to_otf(np.ones((101, 101)), scene.shape)


def test_degrade_is_blur_plus_noise(scene):
    psf = gaussian_psf(2.0)
    clean = degrade(scene, psf)
    np.testing.assert_allclose(clean, convolve(scene, psf, mode="wrap"))
    np.testing.assert_allclose(degrade(scene), scene)
    sigma = noise_sigma_for_bsnr(clean, 30.0)
    noisy = degrade(scene, psf, noise_sigma=sigma, rng=1)
    assert np.std(noisy - clean) == pytest.approx(sigma, rel=0.05)
    assert 10 * np.log10(np.var(clean) / np.var(noisy - clean)) == pytest.approx(30.0, abs=0.5)


def test_noise_models(rng):
    flat = np.full((200, 200), 400.0)
    assert np.std(add_gaussian_noise(flat, 5.0, rng)) == pytest.approx(5.0, rel=0.05)
    # Poisson: variance equals the mean in photon counts (here 100 photons per pixel).
    counts = add_poisson_noise(flat, photons_at_peak=100, rng=rng) * (100 / 400)
    assert np.var(counts) == pytest.approx(100, rel=0.05) and counts.mean() == pytest.approx(
        100, rel=0.01
    )
    ramp = np.tile(np.linspace(0, 1, 200), (200, 1))
    hit = add_salt_pepper(ramp, 0.1, rng)
    changed = hit != ramp
    assert changed.mean() == pytest.approx(0.1, abs=0.01)
    assert set(np.unique(hit[changed])) <= {0.0, 1.0}
    striped = add_stripes(np.zeros((32, 32)), 3.0, (0.25, 0.0))
    np.testing.assert_allclose(striped[0, :4], [3.0, 0.0, -3.0, 0.0], atol=1e-12)
    with pytest.raises(ValueError):
        add_poisson_noise(-flat, 10)
