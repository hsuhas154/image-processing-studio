import numpy as np
import pytest

from ipstudio.core.types import Raster
from ipstudio.visualization.display import composite, percentile_stretch, to_uint8


def test_stretch_maps_percentiles_to_unit_range(rng):
    img = rng.uniform(100, 4000, size=(50, 40))
    out = percentile_stretch(img, 2, 98)
    assert out.min() == 0.0 and out.max() == 1.0
    assert np.mean(out == 0.0) == pytest.approx(0.02, abs=0.01)


def test_shared_stretch_keeps_band_ratios():
    img = np.stack([np.linspace(0, 100, 100).reshape(10, 10)] * 2, axis=2)
    img[:, :, 1] *= 0.5
    out = percentile_stretch(img, 0, 100, per_band=False)
    np.testing.assert_allclose(out[:, :, 1], out[:, :, 0] * 0.5)


def test_nodata_excluded_and_black():
    img = np.full((10, 10), 500.0)
    img[:, 5:] = np.arange(50).reshape(10, 5) + 1000
    img[0, 0] = 0.0
    out = percentile_stretch(img, 0, 100, nodata=0.0)
    assert out[0, 0] == 0.0 and out.max() == 1.0


def test_composite_and_uint8():
    data = np.zeros((4, 4, 4))
    data[:, :, 3] = np.arange(16).reshape(4, 4)
    raster = Raster(data, ("red", "green", "blue", "nir"))
    fcc = composite(raster, ("nir", "red", "green"), low=0, high=100)
    assert fcc.shape == (4, 4, 3) and fcc[:, :, 0].max() == 1.0
    assert to_uint8(np.array([0.0, 0.5, 1.0])).tolist() == [0, 128, 255]
    with pytest.raises(ValueError, match="low must be < high"):
        percentile_stretch(data, 50, 50)


def test_shared_limits_reveal_brightness_change():
    from ipstudio.visualization.display import linear_stretch, percentile_limits

    original = np.linspace(0, 100, 400).reshape(20, 20)
    darker = original * 0.5
    lo, hi = percentile_limits(original, 0, 100)
    assert linear_stretch(darker, lo, hi).max() == pytest.approx(0.5)
    assert percentile_stretch(darker, 0, 100).max() == 1.0  # independent stretch hides it


def test_block_mean_preview_and_streaming_accumulator(rng):
    from ipstudio.core.blocks import ArraySource, BlockOperation, TeeSink, process_blocks
    from ipstudio.visualization.display import PreviewAccumulator, fit_for_display

    image = rng.normal(size=(1003, 1501, 2))
    expected = fit_for_display(image, 250)  # factor 7 does not divide the size
    assert expected.shape == (143, 214, 2)
    np.testing.assert_allclose(expected[1, 2], image[7:14, 14:21].mean(axis=(0, 1)))
    accumulator = PreviewAccumulator(1003, 1501, 250)
    process_blocks(
        ArraySource(image),
        BlockOperation(lambda a: a, halo=0),
        TeeSink(accumulator),
        block_size=300,
        workers=2,
    )
    np.testing.assert_allclose(accumulator.preview, expected, atol=1e-12)


def test_preview_of_whole_write_makes_no_full_copy(rng):
    import tracemalloc

    from ipstudio.visualization.display import PreviewAccumulator

    data = rng.normal(size=(1200, 1100, 3))
    accumulator = PreviewAccumulator(1200, 1100, 200)
    tracemalloc.start()
    tracemalloc.reset_peak()
    accumulator.write((0, 0, 1200, 1100), data)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 0.35 * data.nbytes


def test_finest_visible_period_and_outline():
    from ipstudio.visualization.display import finest_visible_period, outline_box

    assert finest_visible_period(11713, 480) == pytest.approx(2 * 11713 / 480)
    assert finest_visible_period(300, 480) == 2.0  # shown at full size or larger
    boxed = outline_box(np.zeros((50, 60)), 10, 20, 30, 40)
    assert boxed.shape == (50, 60, 3)
    assert boxed[10, 25].tolist() == [1.0, 0.9, 0.0] and boxed[20, 30].sum() == 0.0
