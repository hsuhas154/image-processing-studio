import numpy as np
import pytest

from ipstudio.core.statistics import HistogramAccumulator
from ipstudio.spatial.histogram import (
    array_feed,
    build_equalization,
    equalization_map,
    equalize,
    histogram_bins,
)


def test_equalized_values_are_uniform(rng):
    # A strongly skewed distribution becomes (close to) uniform: its CDF turns linear.
    image = rng.exponential(scale=3.0, size=(300, 400))
    out = equalize(image)
    assert out.min() >= 0.0 and out.max() <= 1.0
    quantiles = np.quantile(out, [0.1, 0.25, 0.5, 0.75, 0.9])
    np.testing.assert_allclose(quantiles, [0.1, 0.25, 0.5, 0.75, 0.9], atol=0.01)


def test_mapping_is_monotonic_and_keeps_band_order(rng):
    image = rng.normal(size=(64, 64, 3)) * np.array([1.0, 2.0, 3.0])
    out = equalize(image)
    order = np.argsort(image.ravel())
    assert np.all(np.diff(out.ravel()[order]) >= -1e-12)  # one monotonic mapping
    # One joint mapping: wherever red > green in the input, it still is (or ties).
    red_above = image[..., 0] > image[..., 1]
    assert np.all(out[..., 0][red_above] >= out[..., 1][red_above])


def test_integer_data_gets_one_exact_bin_per_value():
    assert histogram_bins(3, 10, np.dtype("uint16")) == ((3.0, 11.0), 8)
    span, bins = histogram_bins(0.5, 2.5, np.dtype("float32"), 100)
    assert bins == 100 and span[0] == 0.5 and span[1] > 2.5
    image = np.array([[0, 0, 0, 1], [1, 2, 2, 3]], dtype=np.uint8)
    out = equalize(image)
    # CDF at each value's bin end: 3/8, 5/8, 7/8, 8/8; interpolation puts the value itself at
    # the CDF of the values below it (the bin's lower edge).
    np.testing.assert_allclose(np.unique(out), [0.0, 3 / 8, 5 / 8, 7 / 8])


def test_strips_and_nodata(rng):
    image = rng.normal(size=(250, 90, 2))
    whole = build_equalization(array_feed(image, rows=1000), 2, image.dtype)
    strips = build_equalization(array_feed(image, rows=17), 2, image.dtype)
    np.testing.assert_allclose(whole.levels, strips.levels)
    image[:50] = -9999.0
    out = equalize(image, nodata=-9999.0)
    assert out[50:].min() < 0.01 and out[50:].max() == pytest.approx(1.0)


def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError):
        equalization_map(HistogramAccumulator(1, (0.0, 1.0), 4))
    with pytest.raises(ValueError):
        equalize(np.full((4, 4), 7.0), nodata=7.0)
