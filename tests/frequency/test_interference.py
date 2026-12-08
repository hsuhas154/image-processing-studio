import tracemalloc

import numpy as np
import pytest

from ipstudio.core.blocks import ArraySink, ArraySource, process_blocks
from ipstudio.frequency.frequency_filters import FilterSpec, apply_transfer
from ipstudio.frequency.interference import (
    FIT_BLOCK,
    ClipLevels,
    InterferenceRemoval,
    SinusoidModel,
    detect_clipping,
    fit_sinusoids,
    optimum_window,
    refine_frequencies,
    remove_interference,
)
from ipstudio.frequency.notch import NotchFilter, PeriodicPeak, detect_periodic_peaks

STRIPES_A = (0.0174, 0.0)  # horizontal stripes, period 57.5 px (as in the Wikipedia example)
STRIPES_B = (0.0, 0.0521)  # vertical stripes, period 19.2 px


def sinusoid(shape, f, amplitude, phase=0.0):
    y, x = np.mgrid[: shape[0], : shape[1]]
    return amplitude * np.cos(2 * np.pi * (f[0] * y + f[1] * x) + phase)


def amplitude(image, f, rows=slice(None), cols=slice(None)):
    """Least-squares amplitude of one sinusoid in a region."""
    y, x = np.mgrid[: image.shape[0], : image.shape[1]]
    sub = image[rows, cols]
    theta = 2 * np.pi * (f[0] * y[rows, cols] + f[1] * x[rows, cols])
    design = np.stack([np.cos(theta).ravel(), np.sin(theta).ravel(), np.ones(sub.size)], 1)
    coef = np.linalg.lstsq(design, sub.ravel(), rcond=None)[0]
    return float(np.hypot(coef[0], coef[1]))


@pytest.fixture
def scene(rng):
    """Smooth scene with large bright and dark regions, like a building against the sky."""
    smooth = FilterSpec("lowpass", "gaussian", 0.01).transfer
    base = apply_transfer(rng.normal(size=(720, 960)), smooth)
    base = 110 + 80 * base / np.abs(base).max()
    base[:200] = 235.0  # bright sky: the stripes clip at white here
    return base + rng.normal(size=base.shape) * 2


def test_fit_matches_direct_least_squares(rng, scene):
    assert max(scene.shape) > FIT_BLOCK  # the fit is accumulated over several blocks
    image = (
        scene + sinusoid(scene.shape, STRIPES_A, 20.0, 0.4) + sinusoid(scene.shape, STRIPES_B, 5.0)
    )
    model = fit_sinusoids(image, [STRIPES_A, STRIPES_B])
    y, x = np.mgrid[: image.shape[0], : image.shape[1]]
    columns = []
    for fu, fv in (STRIPES_A, STRIPES_B):
        theta = 2 * np.pi * (fu * y + fv * x)
        columns += [np.cos(theta).ravel(), np.sin(theta).ravel()]
    design = np.stack([*columns, np.ones(image.size)], axis=1)
    direct = np.linalg.lstsq(design, image.ravel(), rcond=None)[0][:-1]
    np.testing.assert_allclose(model.coefficients[0], direct, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(model.amplitudes()[0], [20.0, 5.0], rtol=0.05)
    window = (100, 200, 50, 70)
    expected = (design[:, :-1] @ direct).reshape(image.shape)[100:150, 200:270]
    np.testing.assert_allclose(model.pattern(window), expected, atol=1e-8)


def test_refine_recovers_an_off_grid_frequency(scene):
    true = (0.0123457, 0.0311111)
    image = scene + sinusoid(scene.shape, true, 15.0, 1.0)
    start = (true[0] + 0.0003, true[1] - 0.0002)  # a fraction of a 1/1024 bin off
    refined = refine_frequencies(image, [start])[0]
    assert abs(refined[0] - true[0]) < 2e-5 and abs(refined[1] - true[1]) < 2e-5


def natural_scene(seed):
    """Castle-like test scene: a 1/f random field (as natural images) below an irregular
    skyline of flat bright sky, where added stripes clip at white."""
    rng = np.random.default_rng(seed)
    fu = np.fft.fftfreq(720)[:, None]
    fv = np.fft.fftfreq(960)[None, :]
    spectrum = rng.normal(size=(720, 960)) + 1j * rng.normal(size=(720, 960))
    field = np.fft.ifft2(spectrum / np.maximum(np.hypot(fu, fv), 1 / 720)).real
    base = 110 + 20 * field / field.std()
    skyline = np.full(960, 330.0)
    edges = np.sort(rng.choice(np.arange(40, 920), 12, replace=False))
    for a, b in zip(np.r_[0, edges], np.r_[edges, 960], strict=True):
        skyline[a:b] = rng.uniform(150, 420)
    base[np.arange(720)[:, None] < skyline[None, :]] = 235.0
    return base + rng.normal(size=base.shape) * 2, rng.uniform(0, 2 * np.pi, 2)


def test_clipped_two_component_noise_is_found_and_removed():
    scene, (phase_a, phase_b) = natural_scene(3)
    stripes = sinusoid(scene.shape, STRIPES_A, 40.0, phase_a) + sinusoid(
        scene.shape, STRIPES_B, 10.0, phase_b
    )
    noisy = np.clip(scene + stripes, 0, 255).round()
    assert (noisy == 255).mean() > 0.05  # clipped, as in the real example
    peaks = detect_periodic_peaks(noisy)
    origins = [p.origin for p in peaks]
    assert origins[:2] == ["A", "B"]  # the two primaries come first (ranked by score)
    for f in (STRIPES_A, STRIPES_B):
        assert any((p.fu, p.fv) == pytest.approx(f, abs=5e-4) for p in peaks[:2])

    removal = remove_interference(noisy, peaks, radius=0.005)
    assert removal.restores_clipping and removal.clip.high == 255.0
    clean = removal.apply(noisy)
    plain = remove_interference(noisy, peaks, radius=0.005, restore_clipped=False).apply(noisy)
    notch = NotchFilter.from_peaks(peaks, radius=0.005).apply(noisy)

    def rms(image, where=None):
        error = (image - scene) if where is None else (image - scene)[where]
        return float(np.sqrt(np.mean(error**2)))

    clipped = (noisy >= 255) | (noisy <= 0)
    # Judged against the true scene: restoring clipped pixels halves the error, and the fitted
    # removal beats the notch filter (whose padding also breaks the stripes at the borders).
    assert rms(clean) < 0.6 * rms(plain)
    assert rms(clean, clipped) < 0.3 * rms(plain, clipped)
    assert rms(clean, ~clipped) < rms(plain, ~clipped)
    assert rms(plain) < rms(notch)
    top = (slice(0, 60), slice(None))
    assert amplitude(plain, STRIPES_A, *top) < 0.5 * amplitude(notch, STRIPES_A, *top)
    assert amplitude(clean, STRIPES_A) < 0.05 * 40.0
    assert amplitude(clean, STRIPES_B) < 0.1 * 10.0
    assert abs(plain.mean() - noisy.mean()) < 1.0  # mean brightness kept


def test_clipping_detection():
    rng = np.random.default_rng(0)
    image = rng.integers(20, 230, size=(400, 500)).astype(np.uint8)
    assert not detect_clipping(image).clipped
    flat = image.ravel()
    flat[:20000] = 255  # hard clipping
    flat[20000:22000] = 254  # JPEG-softened neighbours of the clip level
    flat[22000:23000] = 253
    flat[23000:33000] = 0  # 5% of pixels, about 10 times a typical level
    levels = detect_clipping(flat.reshape(image.shape))
    assert (levels.low, levels.high) == (0, 253)
    assert levels.high_fraction == pytest.approx(23000 / flat.size)
    as_float = detect_clipping(flat.reshape(image.shape).astype(np.float64))
    assert (as_float.low, as_float.high) == (0.0, 255.0)  # floats: exact extremes only
    low, high = levels.masks(np.array([0, 1, 252, 253, 255]))
    assert low.tolist() == [True, False, False, False, False]
    assert high.tolist() == [False, False, False, True, True]


def test_restored_clipped_pixels_respect_the_bound():
    scene, (phase_a, _) = natural_scene(5)
    stripes = sinusoid(scene.shape, STRIPES_A, 40.0, phase_a)
    noisy = np.clip(scene + stripes, 0, 255).round()
    peaks = detect_periodic_peaks(noisy)
    removal = remove_interference(noisy, peaks[:1], radius=0.005)
    clean = removal.apply(noisy)
    eta = removal.model.pattern((0, 0, *noisy.shape))
    white = noisy >= 255
    assert white.any()
    # A pixel stored as white had f + eta >= 255: the restored f is at least 255 - eta.
    assert np.all(clean[white] >= 255.0 - eta[white] - 1e-9)


def test_blocked_and_whole_removal_agree(scene):
    image = np.clip(scene + sinusoid(scene.shape, STRIPES_A, 30.0), 0, 255).round()
    removal = remove_interference(image, [PeriodicPeak(*STRIPES_A, 9.0, "A")], radius=0.005)
    assert removal.restores_clipping  # the halo must also cover the fill of clipped pixels
    whole = removal.apply(image)
    sink = ArraySink(*image.shape)
    process_blocks(ArraySource(image), removal.operation(), sink, block_size=256)
    np.testing.assert_allclose(sink.result, whole, atol=1e-6)


def test_multiband_and_nodata(scene):
    stripes = sinusoid(scene.shape, STRIPES_B, 10.0)
    rgb = np.stack([scene + stripes, scene + 0.5 * stripes, scene], axis=2)
    rgb[:100, :100] = -9999.0
    model = fit_sinusoids(rgb, [STRIPES_B], nodata=-9999.0)
    np.testing.assert_allclose(model.amplitudes()[:, 0], [10.0, 5.0, 0.0], atol=0.5)
    removal = InterferenceRemoval(NotchFilter((STRIPES_B,), 0.005), model, 31)
    clean = removal.apply(np.where(rgb == -9999.0, 0.0, rgb))
    assert amplitude(clean[100:, 100:, 0], STRIPES_B) < 0.5


def test_products_are_placed_at_exact_combinations(scene):
    peaks = [
        PeriodicPeak(0.0175, 0.0, 9.0, "A"),
        PeriodicPeak(0.0, 0.052, 8.0, "B"),
        PeriodicPeak(0.0349, -0.0519, 5.0, "2A - B"),  # detector position, slightly off
    ]
    image = scene + sinusoid(scene.shape, STRIPES_A, 20.0) + sinusoid(scene.shape, STRIPES_B, 8.0)
    removal = remove_interference(image, peaks, radius=0.005)
    (au, av), (bu, bv), product = removal.model.frequencies
    assert product == pytest.approx((2 * au - bu, 2 * av - bv), abs=1e-12)


def test_window_and_validation():
    assert optimum_window([STRIPES_A, STRIPES_B]) == 65  # odd, >= 1.1 x 57.5 px
    assert optimum_window([(0.0, 0.25)]) == 31  # floor
    assert optimum_window([(0.0, 0.001)]) == 255  # ceiling
    model = SinusoidModel(((0.0, 0.25),), ((1.0, 0.0),))
    assert "amplitudes=[[1.0]]" in repr(model)
    with pytest.raises(ValueError, match="No valid pixels"):
        fit_sinusoids(np.full((8, 8), 3.0), [(0.0, 0.25)], nodata=3.0)


def test_memory_model_is_an_upper_bound(rng):
    for bands in (1, 3):
        shape = (640, 512) if bands == 1 else (640, 512, bands)
        image = rng.normal(size=shape)
        model = SinusoidModel(
            (STRIPES_A, STRIPES_B), tuple((5.0, 1.0, 2.0, 0.5) for _ in range(bands))
        )
        removal = InterferenceRemoval(
            NotchFilter((STRIPES_A, STRIPES_B), 0.005), model, 65, ClipLevels(-2.0, 2.0), 12.0
        )
        operation = removal.operation()
        tracemalloc.start()
        tracemalloc.reset_peak()
        out = operation.run(image, (0, 0, 640, 512))
        measured = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        del out
        estimate = operation.memory.peak_bytes(640, 512, bands)
        assert measured <= estimate, (
            f"{bands} band(s): {measured / 1e6:.1f} MB > {estimate / 1e6:.1f} MB"
        )
