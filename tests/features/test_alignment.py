import numpy as np
import pytest

from ipstudio.features.alignment import (
    align_bands,
    estimate_shift,
    find_shifts,
    measure_band_shifts,
    reach_of,
    shift_image,
)
from ipstudio.spatial.filters import gaussian_blur


@pytest.fixture
def scene(rng):
    """A PAN and four bands; near infrared shares only part of the others' content."""
    size = (512, 512)
    common, own, plants = (gaussian_blur(rng.normal(size=size), s) * s for s in (1.1, 1.3, 1.5))
    red, green = common + 0.2 * own, common - 0.1 * own
    blue, nir = 0.8 * common + 0.3 * own, plants - 0.5 * common
    return 0.5 * red + 0.4 * green + 0.1 * blue, np.dstack([red, green, blue, nir])


def test_shift_moves_content_and_comes_back(rng):
    image = gaussian_blur(rng.normal(size=(96, 80)), 1.5)
    np.testing.assert_allclose(
        shift_image(image, 2, -1)[12:80, 12:60], image[10:78, 13:61], atol=1e-9
    )
    back = shift_image(shift_image(image, 0.6, -0.4), -0.6, 0.4)
    assert np.abs(back - image)[20:-20, 20:-20].max() < 0.02 * image.std()
    assert shift_image(np.full((40, 40), 7.0), 0.3, 0.3) == pytest.approx(7.0)
    with pytest.raises(ValueError):
        shift_image(image, 9.0, 0.0)


def test_shift_is_local(rng):
    """A window that includes the reach gives the same pixels as the whole image."""
    image, shifts = rng.normal(size=(90, 90)), [(1.4, -0.3)]
    pad = reach_of(shifts)
    part = shift_image(image[30 - pad : 60 + pad, 30 - pad : 60 + pad], *shifts[0])
    np.testing.assert_allclose(
        part[pad:-pad, pad:-pad], shift_image(image, *shifts[0])[30:60, 30:60]
    )


@pytest.mark.parametrize("truth", [(0.1, 0.0), (0.6, -0.4), (1.7, 2.2)])
def test_estimate_finds_a_known_shift(rng, truth):
    image = gaussian_blur(rng.normal(size=(160, 160)), 1.2)
    moved = shift_image(image, *truth)
    assert estimate_shift(image, moved)[:2] == pytest.approx(truth, abs=2e-3)
    # Opposite contrast, as between red and near infrared.
    assert estimate_shift(image, 5 - 2 * moved)[:2] == pytest.approx(truth, abs=2e-3)


def test_aligned_bands_need_nothing(scene):
    found = find_shifts(*scene)
    assert not found.needed
    assert all(s.size < 0.05 for s in found.bands if s)


def test_one_displaced_band_is_found_and_the_others_left_alone(scene):
    pan, ms = scene
    moved = ms.copy()
    moved[:, :, 1] = shift_image(ms[:, :, 1], 0.6, -0.4)
    found = find_shifts(pan, moved)
    assert found.corrections[1] == pytest.approx((0.6, -0.4), abs=0.05)
    assert all(found.corrections[b] == (0.0, 0.0) for b in (0, 2, 3))
    assert all(s.size < 0.1 for s in found.remaining if s)
    repaired = align_bands(moved, found.corrections)[20:-20, 20:-20, 1]
    before = np.abs(moved - ms)[20:-20, 20:-20, 1].mean()
    assert np.abs(repaired - ms[20:-20, 20:-20, 1]).mean() < 0.15 * before


def test_a_shift_common_to_all_bands(scene):
    pan, ms = scene
    moved = np.dstack([shift_image(ms[:, :, b], -0.5, 0.3) for b in range(4)])
    found = find_shifts(pan, moved)
    assert (found.common.dy, found.common.dx) == pytest.approx((-0.5, 0.3), abs=0.03)
    for correction in found.corrections:
        assert correction == pytest.approx((-0.5, 0.3), abs=0.1)


def test_noise_tells_nothing(rng):
    noise = rng.normal(size=(256, 256, 3))
    assert measure_band_shifts(noise[:, :, 0], noise[:, :, 1:]) == [None, None]
    assert not find_shifts(noise[:, :, 0], noise[:, :, 1:]).needed


def test_validation(scene):
    with pytest.raises(ValueError):
        align_bands(scene[1], [(0.0, 0.0)])
