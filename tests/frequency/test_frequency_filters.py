import numpy as np
import pytest

from ipstudio.core.blocks import process_array
from ipstudio.frequency.fft_engine import fft2, ifft2, radial_frequency
from ipstudio.frequency.frequency_filters import (
    FilterSpec,
    apply_transfer,
    filter_operation,
    filter_with_intermediates,
    impulse_response,
    smooth_part_reach,
)

FAMILIES = ["ideal", "gaussian", "butterworth"]
ALL_SPECS = [
    *(FilterSpec(kind, family, 0.1, 3) for kind in ("lowpass", "highpass") for family in FAMILIES),
    *(
        FilterSpec(kind, family, 0.2, 2, width=0.06)
        for kind in ("bandpass", "bandreject")
        for family in FAMILIES
    ),
]


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: f"{s.family}-{s.kind}")
@pytest.mark.parametrize("shape", [(64, 64), (63, 50)])
def test_transfer_is_symmetric_and_output_real(rng, spec, shape):
    """Regression for the old half-pixel centring bug: H(u, v) = H(-u, -v) on every grid."""
    h = spec.transfer(shape)
    m, n = shape
    np.testing.assert_array_equal(h, h[(-np.arange(m)) % m][:, (-np.arange(n)) % n])
    image = rng.uniform(0, 255, size=shape)
    full = ifft2(fft2(image) * h, real=False)
    assert np.abs(full.imag).max() <= 1e-12 * np.abs(full.real).max()
    assert np.all((h >= 0) & (h <= 1))


@pytest.mark.parametrize("family", FAMILIES)
def test_dc_gains_and_complements(family):
    lp = FilterSpec("lowpass", family, 0.1).transfer((32, 32))
    hp = FilterSpec("highpass", family, 0.1).transfer((32, 32))
    assert lp[0, 0] == 1.0 and hp[0, 0] == 0.0
    np.testing.assert_allclose(lp + hp, 1.0)
    br = FilterSpec("bandreject", family, 0.2, width=0.05).transfer((32, 32))
    bp = FilterSpec("bandpass", family, 0.2, width=0.05).transfer((32, 32))
    assert br[0, 0] == 1.0
    np.testing.assert_allclose(br + bp, 1.0)


def test_textbook_gains_at_cutoff():
    d = np.array([0.0, 0.1, 0.2])
    assert FilterSpec("lowpass", "gaussian", 0.1).response(d)[1] == pytest.approx(np.exp(-0.5))
    assert FilterSpec("lowpass", "butterworth", 0.1, 4).response(d)[1] == pytest.approx(0.5)
    assert FilterSpec("lowpass", "ideal", 0.1).response(d).tolist() == [1.0, 1.0, 0.0]
    band = FilterSpec("bandreject", "butterworth", 0.2, 2, width=0.05)
    assert band.response(np.array([0.2]))[0] == 0.0  # zero exactly on the band centre


def test_cutoff_is_size_independent():
    """The same spec removes the same physical frequencies from a tile and from a scene."""
    spec = FilterSpec("lowpass", "ideal", 0.1)
    for n in (64, 640):
        h = spec.transfer((n, n))
        d = radial_frequency((n, n))
        assert np.all(h[d <= 0.1] == 1) and np.all(h[d > 0.1] == 0)
    assert spec.index_units((64, 640)) == pytest.approx((6.4, 64.0))


def test_lowpass_removes_high_frequency_sinusoid():
    # Whole numbers of cycles across the image (3 and 38 per 128 pixels): no leakage.
    x = np.arange(128)
    low = np.cos(2 * np.pi * (3 / 128) * x)[None, :].repeat(128, axis=0)
    high = np.cos(2 * np.pi * (38 / 128) * x)[None, :].repeat(128, axis=0)
    out = apply_transfer(low + high, FilterSpec("lowpass", "butterworth", 0.1, 6).transfer)
    np.testing.assert_allclose(out, low, atol=1e-3)


def test_gaussian_kernel_matches_spatial_gaussian():
    """Convolution theorem: Gaussian H with D0 is a spatial Gaussian with sigma 1 / (2 pi D0)."""
    d0 = 0.05
    h = impulse_response(FilterSpec("lowpass", "gaussian", d0).transfer, 256)
    sigma = 1 / (2 * np.pi * d0)
    r = np.arange(256) - 128
    expected = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * sigma**2))
    np.testing.assert_allclose(h / h.max(), expected / expected.max(), atol=1e-6)


def test_padding_prevents_wrap_around():
    image = np.zeros((64, 64))
    image[:, :4] = 100.0  # bright strip at the left edge only
    spec = FilterSpec("lowpass", "gaussian", 0.05)
    reach = smooth_part_reach(spec)[0]
    wrapped = apply_transfer(image, spec.transfer, pad=0)
    padded = apply_transfer(image, spec.transfer, pad=reach)
    assert wrapped[:, -1].mean() > 1.0  # left-edge brightness leaked to the right edge
    assert padded[:, -1].mean() < 1e-3


def test_reach_grows_with_butterworth_order_and_ideal_is_not_local():
    reaches = [
        smooth_part_reach(FilterSpec("lowpass", "butterworth", 0.05, n))[0] for n in (1, 2, 4)
    ]
    assert reaches == sorted(reaches)
    assert smooth_part_reach(FilterSpec("lowpass", "gaussian", 0.05)) == (11, True)
    assert smooth_part_reach(FilterSpec("lowpass", "ideal", 0.05))[1] is False


@pytest.mark.parametrize(
    "spec",
    [
        FilterSpec("lowpass", "gaussian", 0.04),
        FilterSpec("highpass", "butterworth", 0.05, 2),
        FilterSpec("bandreject", "gaussian", 0.2, width=0.08),
    ],
    ids=lambda s: f"{s.family}-{s.kind}",
)
def test_blocked_filtering_matches_whole_image(rng, spec):
    image = rng.uniform(0, 4095, size=(300, 260, 2))
    op = filter_operation(spec)
    whole = apply_transfer(image, spec.transfer, pad=op.halo)
    blocked = process_array(image, op, block_size=96, workers=3)
    scale = np.abs(whole).max()
    assert np.abs(blocked - whole).max() <= 2e-3 * scale


def test_intermediates_and_validation(rng):
    image = rng.normal(size=(40, 30))
    res = filter_with_intermediates(image, FilterSpec("highpass", "gaussian", 0.1).transfer, pad=5)
    assert res.spectrum.shape == (50, 40) and res.output.shape == (40, 30)
    np.testing.assert_allclose(res.filtered_spectrum, res.spectrum * res.transfer)
    with pytest.raises(ValueError, match="cutoff"):
        FilterSpec("lowpass", "gaussian", 0.0)
    with pytest.raises(ValueError, match="width"):
        FilterSpec("bandpass", "gaussian", 0.2)
    with pytest.raises(ValueError, match="width applies"):
        FilterSpec("lowpass", "gaussian", 0.2, width=0.1)
    with pytest.raises(ValueError, match="order"):
        FilterSpec("lowpass", "butterworth", 0.2, order=0)
