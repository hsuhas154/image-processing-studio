import numpy as np
import pytest

from ipstudio.frequency import fft_engine as fe


@pytest.mark.parametrize("shape", [(8, 8), (7, 12), (16, 5)])
def test_naive_dft_matches_numpy(rng, shape):
    image = rng.normal(size=shape)
    np.testing.assert_allclose(fe.dft2_naive(image), np.fft.fft2(image), atol=1e-10)
    np.testing.assert_allclose(fe.idft2_naive(fe.dft2_naive(image)).real, image, atol=1e-12)


@pytest.mark.parametrize("shape", [(1, 1), (8, 16), (64, 32)])
def test_radix2_fft_matches_numpy(rng, shape):
    image = rng.normal(size=shape)
    np.testing.assert_allclose(fe.fft2_radix2(image), np.fft.fft2(image), atol=1e-9)


def test_radix2_rejects_other_lengths():
    with pytest.raises(ValueError, match="power-of-two"):
        fe.fft_radix2(np.ones(12))


def test_round_trip_and_parseval(rng):
    image = rng.uniform(0, 4095, size=(37, 50))
    spectrum = fe.fft2(image)
    np.testing.assert_allclose(fe.ifft2(spectrum), image, atol=1e-9)
    # Parseval: sum |f|^2 = (1 / MN) sum |F|^2
    assert np.sum(image**2) == pytest.approx(fe.power_spectrum(spectrum).sum() / image.size)


def test_real_input_has_hermitian_spectrum(rng):
    spectrum = fe.fft2(rng.normal(size=(20, 31)))
    m, n = spectrum.shape
    mirrored = np.conj(spectrum[(-np.arange(m)) % m][:, (-np.arange(n)) % n])
    np.testing.assert_allclose(spectrum, mirrored, atol=1e-9)


def test_dc_term_is_sum_and_center_moves_it(rng):
    image = rng.normal(size=(10, 9))
    spectrum = fe.fft2(image)
    assert spectrum[0, 0] == pytest.approx(image.sum())
    assert fe.center(spectrum)[5, 4] == spectrum[0, 0]
    np.testing.assert_array_equal(fe.uncenter(fe.center(spectrum)), spectrum)


def test_frequency_grid_units_and_symmetry():
    fu, fv = fe.frequency_grid((4, 6))
    assert fu.ravel().tolist() == [0.0, 0.25, -0.5, -0.25]
    assert fv.shape == (1, 6) and fv[0, 1] == pytest.approx(1 / 6)
    d = fe.radial_frequency((9, 14))
    m, n = d.shape
    np.testing.assert_array_equal(d, d[(-np.arange(m)) % m][:, (-np.arange(n)) % n])
    assert d[0, 0] == 0.0


def test_sinusoid_peaks_at_its_frequency():
    n = 64
    x = np.arange(n)
    image = np.cos(2 * np.pi * 0.125 * x)[None, :].repeat(n, axis=0)  # 0.125 cycles/pixel
    mag = fe.magnitude(fe.fft2(image))
    peaks = np.argwhere(mag > mag.max() / 2)
    assert {tuple(p) for p in peaks} == {(0, 8), (0, n - 8)}


def test_pad_reflect():
    image = np.arange(6.0).reshape(2, 3)
    padded = fe.pad_reflect(image, 2)
    assert padded.shape == (6, 7)
    np.testing.assert_array_equal(padded[2:4, 2:5], image)
    assert fe.pad_reflect(image, 0) is image
    assert fe.pad_reflect(np.zeros((3, 3, 2)), 1).shape == (5, 5, 2)
