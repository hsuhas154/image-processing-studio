import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from ipstudio.core.blocks import process_array
from ipstudio.frequency.frequency_filters import FilterSpec, apply_transfer
from ipstudio.frequency.notch import (
    NotchFilter,
    PeriodicPeak,
    detect_periodic_peaks,
)

N = 256
STRIPES = [(0.0, 32 / N), (40 / N, 24 / N)]  # vertical stripes (period 8 px) and a diagonal


@pytest.fixture
def striped(rng):
    smooth = FilterSpec("lowpass", "gaussian", 0.05).transfer
    scene = apply_transfer(rng.normal(size=(N, N)) * 50, smooth) + 1000
    scene += rng.normal(size=(N, N)) * 2  # sensor noise floor
    y, x = np.mgrid[:N, :N]
    noise = sum(6 * np.cos(2 * np.pi * (fu * y + fv * x)) for fu, fv in STRIPES)
    return scene, noise


def component_power(image, fu, fv):
    y, x = np.mgrid[: image.shape[0], : image.shape[1]]
    return abs(np.sum((image - image.mean()) * np.exp(-2j * np.pi * (fu * y + fv * x)))) ** 2


def test_detects_injected_stripes(striped):
    scene, noise = striped
    peaks = detect_periodic_peaks(scene + noise)
    found = {(round(p.fu * N), round(p.fv * N)) for p in peaks}
    assert {(0, 32), (40, 24)} <= found
    assert len(peaks) == 2  # nothing spurious in a smooth scene
    # Sub-bin refinement moves the estimate by a small fraction of a bin.
    assert min(p.period_pixels for p in peaks) == pytest.approx(N / np.hypot(40, 24), rel=1e-3)
    assert detect_periodic_peaks(scene) == []


def test_notch_filter_is_exact_without_leakage(striped):
    """Bin-exact stripes, no padding: the notch removes them to round-off level."""
    scene, noise = striped
    cleaned = NotchFilter(tuple(STRIPES), radius=0.02).transfer((N, N))
    out = apply_transfer(scene + noise, lambda shape: cleaned)
    for fu, fv in STRIPES:
        assert (
            10 * np.log10(component_power(scene + noise, fu, fv) / component_power(out, fu, fv))
            > 100
        )


@pytest.mark.parametrize(
    "stripes", [STRIPES, [(0.0, 1 / 7.3), (0.151, 0.093)]], ids=["bin-exact", "off-bin"]
)
def test_detect_and_remove_with_padding(rng, striped, stripes):
    """The realistic path: detect, then filter with reflect padding (as block processing does)."""
    scene, _ = striped
    y, x = np.mgrid[:N, :N]
    noise = sum(6 * np.cos(2 * np.pi * (fu * y + fv * x)) for fu, fv in stripes)
    noisy = scene + noise
    peaks = detect_periodic_peaks(noisy)
    assert len(peaks) == len(stripes)
    cleaned = NotchFilter.from_peaks(peaks, radius=0.02).apply(noisy)
    for fu, fv in stripes:
        gain = component_power(noisy, fu, fv) / component_power(cleaned, fu, fv)
        assert 10 * np.log10(gain) > 25
    residual_db = 20 * np.log10(
        np.sqrt(np.mean(noise**2)) / np.sqrt(np.mean((cleaned - scene) ** 2))
    )
    assert residual_db > 15  # total stripe error reduced more than 30-fold in power


def test_notch_pass_isolates_the_pattern_and_is_symmetric(striped):
    scene, noise = striped
    reject = NotchFilter(tuple(STRIPES), radius=0.01)
    passing = NotchFilter(tuple(STRIPES), radius=0.01, kind="pass")
    h = reject.transfer((N, N))
    np.testing.assert_allclose(h + passing.transfer((N, N)), 1.0)
    idx = (-np.arange(N)) % N
    np.testing.assert_allclose(h, h[idx][:, idx], atol=1e-15)
    pattern = passing.apply(scene + noise)
    assert np.corrcoef(pattern.ravel(), noise.ravel())[0, 1] > 0.95


def test_notch_full_scene_operation(striped):
    scene, noise = striped
    notch = NotchFilter(tuple(STRIPES), radius=0.02)
    op = notch.operation()
    whole = apply_transfer(scene + noise, notch.transfer, pad=op.halo)
    blocked = process_array(scene + noise, op, block_size=100, workers=2)
    assert np.abs(blocked - whole).max() < 2e-3 * np.abs(whole).max()


def test_validation():
    with pytest.raises(ValueError, match="at least one"):
        NotchFilter((), radius=0.01)
    with pytest.raises(ValueError, match="outside"):
        NotchFilter(((0.7, 0.0),), radius=0.01)
    with pytest.raises(ValueError, match="radius"):
        NotchFilter(((0.1, 0.0),), radius=0.0)
    assert PeriodicPeak(0.0, 0.25, 9.0).period_pixels == 4.0


def test_averaged_spectrum_and_large_image_detection(rng):
    from ipstudio.frequency.fft_engine import averaged_power_spectrum
    from ipstudio.io.samples import synthetic_scene

    scene = synthetic_scene(2200, seed=4)
    y, x = np.mgrid[:2200, :2200]
    striped = (
        scene + 8 * np.cos(2 * np.pi * 0.25 * x) + 6 * np.cos(2 * np.pi * (0.1 * y + 0.15 * x))
    )
    assert averaged_power_spectrum(striped, 512).shape == (512, 512)
    assert detect_periodic_peaks(scene) == []  # straight roads give ridges, not peaks
    found = {(round(p.fu, 2), round(p.fv, 2)) for p in detect_periodic_peaks(striped)}
    assert found == {(0.0, 0.25), (0.1, 0.15)}
    rgb = np.stack([striped, striped, striped], axis=2)
    peaks = detect_periodic_peaks(rgb, band=lambda tile: tile[:, :, 1])
    assert {(round(p.fu, 2), round(p.fv, 2)) for p in peaks} == found
    with pytest.raises(ValueError, match="band function"):
        detect_periodic_peaks(rgb)


def test_averaged_spectrum_reports_tile_count(rng):
    from ipstudio.frequency.fft_engine import averaged_power_spectrum

    image = rng.normal(size=(600, 900))
    power, tiles = averaged_power_spectrum(image, 256, return_count=True)
    # Rows start at 0, 128, 256; columns at 0, 128, ..., 640 (half-overlapping tiles).
    assert power.shape == (256, 256) and tiles == 3 * 6
    small = averaged_power_spectrum(image, 256, max_tiles=5)
    assert small.shape == (256, 256)


def test_analysis_amplitude_chooses_exact_or_averaged(rng):
    from ipstudio.frequency.fft_engine import (
        analysis_amplitude,
        averaged_power_spectrum,
        windowed_amplitude,
    )

    small = rng.normal(size=(300, 400))
    amplitude, how = analysis_amplitude(small, tile=512)
    np.testing.assert_allclose(amplitude, windowed_amplitude(small))
    assert how.startswith("exact")
    # Wider than the tile on one side only: averaged over square tiles of the shorter side.
    wide = rng.normal(size=(300, 700))
    amplitude, how = analysis_amplitude(wide, tile=512)
    assert amplitude.shape == (300, 300)
    np.testing.assert_allclose(amplitude**2, averaged_power_spectrum(wide, 512), rtol=1e-12)
    assert how == "averaged over 3 tiles of 300 px (Hann-windowed, Welch)"
    with pytest.raises(ValueError):
        analysis_amplitude(rng.normal(size=(64, 64, 3)))


def test_low_frequency_stripes_next_to_scene_ridges(rng):
    """Stripes tens of pixels apart sit close to DC, among the scene's strongest structures.

    A ring-wide background is dominated there by the axes and edge ridges of the scene and hid
    such stripes; the local (CFAR) background finds them.
    """
    smooth = FilterSpec("lowpass", "gaussian", 0.01).transfer
    scene = apply_transfer(rng.normal(size=(720, 960)), smooth)
    scene = 128 + 100 * scene / np.abs(scene).max()
    scene[300:, 200:700] -= 60  # a large dark block: strong axis ridges near DC
    y = np.arange(720)[:, None]
    noisy = scene + 40 * np.cos(2 * np.pi * 0.0174 * y)
    # A deliberately hard case: the block's straight edges put a strong ridge exactly on the
    # stripes' axis. The stripes score about 4.9 here (3.4 with a ring-wide background).
    peaks = detect_periodic_peaks(noisy, threshold=4.5)
    assert peaks and peaks[0].origin == "A"
    assert (peaks[0].fu, peaks[0].fv) == pytest.approx((0.0174, 0.0), abs=5e-4)
    assert detect_periodic_peaks(scene, threshold=4.5) == []


def test_product_labels():
    from ipstudio.frequency.notch import _combination

    assert _combination((2, -1), ["A", "B"]) == "2A - B"
    assert _combination((1, 1, 0), ["A", "B", "C"]) == "A + B"
    assert _combination((0, 3), ["A", "B"]) == "3B"


def test_notch_radius_is_capped_clear_of_dc():
    near = NotchFilter(((0.0174, 0.0), (0.0, 0.25)), radius=0.02)
    assert near.radii() == pytest.approx((0.0174 / 4, 0.02))
    h = near.transfer((720, 960))
    assert h[0, 0] > 0.999  # the mean brightness is kept
    assert near.reach() >= NotchFilter(((0.0, 0.25),), radius=0.02).reach()
    with pytest.raises(ValueError, match="DC"):
        NotchFilter(((0.0, 0.0),), radius=0.01)


def test_response_at_matches_the_fft_grid_and_zooms():
    from ipstudio.frequency.fft_engine import frequency_grid
    from ipstudio.visualization.spectra import gain_panel

    notch = NotchFilter(((0.0174, 0.0), (0.0, 0.0521), (0.0348, -0.0521)), radius=0.005)
    np.testing.assert_allclose(
        notch.response_at(*frequency_grid((96, 128))), notch.transfer((96, 128)), atol=1e-15
    )
    panel = gain_panel(notch.transfer, evaluate=notch.response_at, extent=0.1, size=200)
    # +-0.1 over 200 samples: 0.001 per sample, DC at index 100. The nearest sample lies up to
    # half a sample from each notch centre, where a notch of radius 0.0044 still passes < 1%.
    assert panel[100, 100] > 0.999  # the mean is untouched
    assert panel[100 + round(0.0174 / 0.001), 100] < 0.01  # notch at (0.0174, 0)
    assert panel[100, 100 + round(0.0521 / 0.001)] < 0.01  # notch at (0, 0.0521)
    assert panel[100 - round(0.0174 / 0.001), 100] < 0.01  # and its mirror


@pytest.mark.parametrize("size", [512, 1100])
def test_detection_does_not_depend_on_units(rng, size):
    """A faint pattern is found in reflectances as in digital numbers (and nothing more)."""
    y, x = np.mgrid[:size, :size]
    scene = gaussian_filter(rng.normal(size=(size, size)), 1.5)
    image = 2000 + 300 * scene / scene.std() + 4 * np.cos(2 * np.pi * (0.31 * y + 0.22 * x))
    found = [detect_periodic_peaks(image * unit) for unit in (1e-4, 1.0, 1e4)]
    assert len(found[0]) == 1 and (found[0][0].fu, found[0][0].fv) == pytest.approx(
        (0.31, 0.22), abs=1e-3
    )
    for other in found[1:]:
        assert other[0].prominence == pytest.approx(found[0][0].prominence)
    assert detect_periodic_peaks(np.full((64, 64), 3.0)) == []
