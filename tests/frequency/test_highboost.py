import numpy as np
import pytest
from scipy import ndimage

from ipstudio.core.blocks import process_array
from ipstudio.frequency.frequency_filters import FilterSpec, apply_transfer
from ipstudio.frequency.highboost import (
    EmphasisFilter,
    enhance,
    highboost,
    laplacian_sharpening_transfer,
    laplacian_transfer,
)
from ipstudio.io.color import rgb_to_ycbcr


def test_boost_one_is_identity_and_dc_gain_is_one(rng):
    image = rng.uniform(0, 255, size=(50, 40))
    np.testing.assert_allclose(highboost(image, "gaussian", 0.1, 1.0), image, atol=1e-9)
    hb = EmphasisFilter.highboost("butterworth", 0.1, 3.0)
    assert hb.dc_gain == 1.0 and hb.transfer((16, 16))[0, 0] == 1.0
    out = highboost(image, "butterworth", 0.1, 3.0)
    assert out.mean() == pytest.approx(image.mean(), rel=1e-3)  # brightness preserved


def test_highboost_equals_unsharp_masking(rng):
    """1 + (A - 1) H_hp  ==  f + (A - 1)(f - f_lp)."""
    image = rng.uniform(0, 255, size=(64, 64))
    a = 2.5
    lp = FilterSpec("lowpass", "gaussian", 0.08)
    blurred = apply_transfer(image, lp.transfer)
    expected = image + (a - 1) * (image - blurred)
    out = apply_transfer(image, EmphasisFilter.highboost("gaussian", 0.08, a).transfer)
    np.testing.assert_allclose(out, expected, atol=1e-9)


def test_matches_original_project_formulation():
    """The earlier project used Hb = r + (1 - r) L; same filter for A = r."""
    lp = FilterSpec("lowpass", "gaussian", 0.1).transfer((32, 32))
    old = 1.7 + (1 - 1.7) * lp
    np.testing.assert_allclose(
        EmphasisFilter.highboost("gaussian", 0.1, 1.7).transfer((32, 32)), old, atol=1e-15
    )


def test_luminance_mode_keeps_chroma(rng):
    rgb = rng.uniform(0, 255, size=(48, 48, 3))
    hb = EmphasisFilter.highboost("gaussian", 0.1, 3.0)
    out = enhance(rgb, hb.transfer, pad=hb.reach(), representation="luminance")
    np.testing.assert_allclose(rgb_to_ycbcr(out)[:, :, 1:], rgb_to_ycbcr(rgb)[:, :, 1:], atol=1e-9)
    per_band = enhance(rgb, hb.transfer, pad=hb.reach(), representation="per_band")
    assert not np.allclose(rgb_to_ycbcr(per_band)[:, :, 1:], rgb_to_ycbcr(rgb)[:, :, 1:])


def test_discrete_laplacian_matches_spatial_stencil(rng):
    image = rng.normal(size=(40, 37))
    spatial = ndimage.laplace(image, mode="wrap")  # circular, like the unpadded FFT
    freq = apply_transfer(image, lambda s: laplacian_transfer(s, discrete=True))
    np.testing.assert_allclose(freq, spatial, atol=1e-10)
    sharpened = apply_transfer(image, lambda s: laplacian_sharpening_transfer(s, 0.5))
    np.testing.assert_allclose(sharpened, image - 0.5 * spatial, atol=1e-10)
    cont = laplacian_transfer((64, 64), discrete=False)
    disc = laplacian_transfer((64, 64), discrete=True)
    assert cont[0, 1] == pytest.approx(disc[0, 1], rel=1e-2)  # agree at low frequency


def test_full_scene_operation_matches_whole_image(rng):
    image = rng.uniform(0, 4095, size=(260, 230))
    hb = EmphasisFilter.highboost("gaussian", 0.05, 2.0)
    op = hb.operation()
    whole = enhance(image, hb.transfer, pad=op.halo)
    blocked = process_array(image, op, block_size=80, workers=2)
    assert np.abs(blocked - whole).max() <= 2e-3 * np.abs(whole).max()


def test_validation():
    with pytest.raises(ValueError, match="Boost factor"):
        EmphasisFilter.highboost("gaussian", 0.1, 0.5)
    with pytest.raises(ValueError, match="non-negative"):
        EmphasisFilter("gaussian", 0.1, k1=-1.0)
    with pytest.raises(ValueError, match="cutoff"):
        EmphasisFilter("gaussian", 0.9)
    with pytest.raises(ValueError, match="representation"):
        enhance(np.ones((4, 4)), lambda s: np.ones(s), representation="hsv")
