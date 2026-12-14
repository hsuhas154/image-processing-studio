import numpy as np
import pytest

from ipstudio.fusion.resolution import (
    Geometry,
    degrade_to_ms,
    estimate_blur,
    nyquist_gain,
    upsample_to_pan,
)
from ipstudio.restoration.degradation import gaussian_sigma_for_mtf
from ipstudio.spatial.filters import gaussian_blur


def _plane(geometry, size, kind):
    """A linear ramp in PAN coordinates, sampled at the PAN or at the MS pixel centres."""
    if kind == "pan":
        rows = cols = np.arange(size * geometry.ratio, dtype=float)
    else:
        rows, cols = geometry.centres(size, 0), geometry.centres(size, 1)
    return 3.0 * rows[:, None] - 2.0 * cols[None, :] + 50.0


@pytest.mark.parametrize("ratio", [2, 3, 4])
@pytest.mark.parametrize("offset", [(0.0, 0.0), (-0.5, -0.5), (0.25, -0.75)])
def test_both_directions_keep_the_position(ratio, offset):
    """A ramp is unchanged by blur and by interpolation, so any shift would show."""
    geometry = Geometry(ratio, offset, sigma=0.5 * ratio)
    pan, ms = (_plane(geometry, 24, kind) for kind in ("pan", "ms"))
    inner = (slice(4, -4), slice(4, -4))
    np.testing.assert_allclose(degrade_to_ms(pan, geometry)[inner], ms[inner], atol=5e-3)
    wide = (slice(4 * ratio, -4 * ratio),) * 2
    np.testing.assert_allclose(upsample_to_pan(ms, geometry)[wide], pan[wide], atol=1e-9)


def test_windows_equal_the_whole(rng):
    geometry = Geometry(4, (-0.5, 0.0), 2.0)
    ms = rng.normal(size=(32, 40, 2))
    whole = upsample_to_pan(ms, geometry)
    part = upsample_to_pan(ms[8:24, 8:30], geometry, (30, 50), origin=(10, 12))
    np.testing.assert_allclose(part, whole[42:72, 44:94], atol=1e-12)
    pan = rng.normal(size=(128, 160))
    low = degrade_to_ms(pan, geometry)
    piece = degrade_to_ms(pan[16:112, 20:150], geometry, (8, 10), origin=(-16, -12))
    np.testing.assert_allclose(piece, low[8:16, 8:18], atol=1e-12)


def test_interpolation_passes_through_the_samples(rng):
    geometry = Geometry(3)  # odd ratio, no offset: MS centres fall on PAN pixels
    ms = rng.normal(size=(20, 20))
    np.testing.assert_allclose(upsample_to_pan(ms, geometry)[1::3, 1::3], ms, atol=1e-12)


def test_gain_is_the_inverse_of_the_sensor_formula():
    for ratio, gain in ((2, 0.3), (4, 0.15)):
        sigma = gaussian_sigma_for_mtf(gain, ratio)
        assert nyquist_gain(sigma, ratio) == pytest.approx(gain)


@pytest.mark.parametrize("ratio, sigma", [(2, 0.95), (4, 2.0), (4, 3.5)])
def test_blur_is_recovered_from_the_pair(rng, ratio, sigma):
    """Four bands whose weighted sum is the PAN's scene, blurred and sampled like an MS image."""
    parts = [gaussian_blur(rng.normal(size=(384, 384)), s) * s for s in (0.6, 1.5, 4.0, 9.0)]
    mix = rng.uniform(0.2, 1.0, size=(4, 4))
    bands = np.tensordot(np.stack(parts, axis=2), mix, axes=1)
    pan = bands @ np.array([0.1, 0.3, 0.4, 0.2])
    geometry = Geometry(ratio, (-0.5, -0.5), sigma)
    found = estimate_blur(pan, degrade_to_ms(bands, geometry), ratio, (-0.5, -0.5))
    assert found.sigma == pytest.approx(sigma, rel=0.01)
    assert found.explained > 0.999 and not found.at_limit
    wrong = estimate_blur(pan, degrade_to_ms(bands, geometry), ratio, (0.5, 0.5))
    assert wrong.explained < found.explained


def test_geometry_validation():
    for bad in ({"ratio": 1}, {"ratio": 2.5}, {"ratio": 4, "sigma": 0.0}):
        with pytest.raises(ValueError):
            Geometry(**bad)
