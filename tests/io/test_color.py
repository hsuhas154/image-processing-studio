import numpy as np
import pytest

from ipstudio.io import color


def test_ycbcr_round_trip_any_range(rng):
    rgb = rng.uniform(0, 4095, size=(16, 12, 3))
    np.testing.assert_allclose(color.ycbcr_to_rgb(color.rgb_to_ycbcr(rgb)), rgb, atol=1e-9)


def test_gray_pixels_have_zero_chroma():
    gray = np.full((4, 4, 3), 0.6)
    ycbcr = color.rgb_to_ycbcr(gray)
    np.testing.assert_allclose(ycbcr[:, :, 0], 0.6)
    np.testing.assert_allclose(ycbcr[:, :, 1:], 0.0, atol=1e-12)
    np.testing.assert_allclose(color.rgb_to_gray(gray), 0.6)


def test_luma_weights_sum_to_one():
    assert color.LUMA_WEIGHTS.sum() == pytest.approx(1.0)


def test_srgb_round_trip_and_endpoints():
    v = np.linspace(0, 1, 101)
    np.testing.assert_allclose(color.linear_to_srgb(color.srgb_to_linear(v)), v, atol=1e-12)
    assert color.srgb_to_linear(np.array([0.0, 1.0])).tolist() == [0.0, 1.0]


def test_rejects_non_rgb():
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        color.rgb_to_gray(np.zeros((4, 4)))
