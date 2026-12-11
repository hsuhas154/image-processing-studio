import numpy as np
import pytest

from ipstudio.evaluation.image_quality import psnr
from ipstudio.restoration.boundaries import (
    is_mirror_symmetric,
    periodic_smooth,
    restore_with_borders,
)
from ipstudio.restoration.degradation import (
    Blur,
    defocus_psf,
    degrade,
    gaussian_psf,
    motion_psf,
    noise_sigma_for_bsnr,
)
from ipstudio.restoration.wiener import constrained_least_squares, wiener_filter
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def scene(rng):
    """A non-periodic textured scene: a ramp plus several scales of texture."""
    y, x = np.mgrid[0:192, 0:224]
    parts = [gaussian_blur(rng.normal(size=y.shape), s) * a for s, a in ((1, 20), (4, 80))]
    return 600 + 2.0 * x + 1.0 * y + sum(parts)


def test_mirror_symmetry_of_blurs():
    assert is_mirror_symmetric(Blur(sigma=1.0))
    assert is_mirror_symmetric(Blur(psf=gaussian_psf(1.5)))
    assert is_mirror_symmetric(Blur(psf=defocus_psf(3)))
    assert is_mirror_symmetric(Blur(psf=motion_psf(9, 0)))  # horizontal: its mirror is itself
    assert not is_mirror_symmetric(Blur(psf=motion_psf(9, 30)))


def test_periodic_smooth_decomposition(scene):
    periodic, smooth = periodic_smooth(scene)
    np.testing.assert_allclose(periodic + smooth, scene, atol=1e-9)
    # The periodic part wraps around without a jump...
    jump = np.abs(periodic[:, 0] - periodic[:, -1]).mean()
    assert jump < 0.01 * np.abs(scene[:, 0] - scene[:, -1]).mean()
    # ...and the smooth part is harmonic: zero Laplacian away from the borders (its source).
    inner = smooth[1:-1, 1:-1]
    laplacian = (
        smooth[:-2, 1:-1] + smooth[2:, 1:-1] + smooth[1:-1, :-2] + smooth[1:-1, 2:] - 4 * inner
    )
    assert np.abs(laplacian).max() < 1e-9 * np.ptp(scene)


def test_restore_with_borders_chooses_by_symmetry(scene):
    seen = []

    def record(data, pad):
        seen.append(pad)
        return data

    restore_with_borders(scene, Blur(psf=defocus_psf(3)), record)
    restore_with_borders(scene, Blur(psf=motion_psf(9, 30)), record)
    assert seen == [32, 0]  # mirror padding, then the periodic part restored circularly
    out = restore_with_borders(
        np.stack([scene, scene], axis=2), Blur(psf=motion_psf(9, 30)), record
    )
    np.testing.assert_allclose(out[:, :, 1], scene, atol=1e-9)  # p + s rebuilds the image


def test_directional_blur_borders(scene, rng):
    blur = Blur(psf=motion_psf(9, 30))
    blurred = degrade(scene, blur.psf, boundary="symmetric")
    noisy = blurred + rng.normal(0, noise_sigma_for_bsnr(blurred, 35.0), blurred.shape)
    span = float(np.ptp(scene))
    automatic = psnr(scene, wiener_filter(noisy, blur), span)  # periodic-plus-smooth
    mirrored = psnr(scene, wiener_filter(noisy, blur, pad=32), span)
    assert automatic > psnr(scene, noisy, span) + 1.0
    assert automatic > mirrored - 1.0  # a ramp scene: mirroring is good here, the split close


def test_cls_improves_a_non_periodic_image(scene, rng):
    """CLS once fell below the degraded input: its residual counted the border jump."""
    span = float(np.ptp(scene))
    for blur in (Blur(psf=motion_psf(9, 30)), Blur(psf=defocus_psf(3))):
        blurred = degrade(scene, blur.psf, boundary="symmetric")
        noisy = blurred + rng.normal(0, noise_sigma_for_bsnr(blurred, 30.0), blurred.shape)
        restored = constrained_least_squares(noisy, blur).image
        assert psnr(scene, restored, span) > psnr(scene, noisy, span) + 1.0
