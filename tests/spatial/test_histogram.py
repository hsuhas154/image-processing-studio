import numpy as np
import pytest

from ipstudio.core.statistics import HistogramAccumulator
from ipstudio.spatial.histogram import (
    array_feed,
    build_equalization,
    build_histogram,
    equalization_map,
    equalize,
    histogram_bins,
    match_histograms,
    matching_map,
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
    np.testing.assert_allclose(whole.outputs, strips.outputs)
    image[:50] = -9999.0
    out = equalize(image, nodata=-9999.0)
    assert out[50:].min() < 0.01 and out[50:].max() == pytest.approx(1.0)


def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError):
        equalization_map(HistogramAccumulator(1, (0.0, 1.0), 4))
    with pytest.raises(ValueError):
        equalize(np.full((4, 4), 7.0), nodata=7.0)


def test_matching_gives_the_reference_quantiles(rng):
    source = rng.normal(50, 15, (128, 128))
    reference = rng.normal(200, 40, (128, 128))
    matched = match_histograms(source, reference)
    q = [1, 10, 50, 90, 99]
    np.testing.assert_allclose(np.percentile(matched, q), np.percentile(reference, q), atol=1e-6)
    assert matched.mean() == pytest.approx(reference.mean(), abs=0.01)


def test_matching_an_image_to_itself_changes_nothing(rng):
    floats = rng.normal(100, 25, (64, 64))
    np.testing.assert_array_equal(match_histograms(floats, floats), floats)
    twelve_bit = rng.integers(0, 4096, (100, 150)).astype(np.uint16)
    np.testing.assert_array_equal(match_histograms(twelve_bit, twelve_bit), twelve_bit)


def test_matching_keeps_order_and_works_across_sizes(rng):
    gradient = np.add.outer(np.arange(64) * 4.0, np.arange(64) * 0.5)
    matched = match_histograms(gradient, rng.normal(500, 100, (64, 64)))
    order = np.argsort(gradient.ravel(), kind="stable")
    assert np.all(np.diff(matched.ravel()[order]) >= -1e-9)  # monotonic, ties kept together
    pan, ms = rng.normal(80, 20, (256, 256)), rng.normal(120, 30, (64, 64))
    out = match_histograms(pan, ms)
    assert out.shape == pan.shape and out.mean() == pytest.approx(ms.mean(), abs=0.1)


def test_robust_matching_ignores_outliers(rng):
    source = rng.normal(50, 15, (128, 128))
    reference = rng.normal(200, 40, (128, 128))
    source[0, :5] = 1e4  # a few specular or saturated pixels
    plain = match_histograms(source, reference)
    robust = match_histograms(source, reference, tails=0.5)
    ceiling = np.percentile(reference, 99.5)
    assert np.allclose(robust[0, :5], ceiling) and plain[0, 0] > ceiling
    with pytest.raises(ValueError, match="tails"):
        match_histograms(source, reference, tails=60)


def test_matching_per_band_and_nodata(rng):
    source = rng.normal(10, 2, (50, 60, 2))
    reference = np.stack([rng.normal(100, 5, (40, 40)), rng.normal(-3, 1, (40, 40))], axis=2)
    source[:5, :5] = -9999.0
    out = match_histograms(source, reference, nodata=-9999.0)
    assert np.all(out[:5, :5] == -9999.0)  # nodata untouched
    assert out[5:, 5:, 0].mean() == pytest.approx(100, abs=0.5)
    assert out[5:, 5:, 1].mean() == pytest.approx(-3, abs=0.2)
    with pytest.raises(ValueError, match="Band counts"):
        match_histograms(source, reference[:, :, 0])


def test_streamed_matching_map_agrees_with_exact_matching(rng):
    source = rng.gamma(2.0, 300, (400, 500)).astype(np.float32)
    reference = rng.normal(1000, 200, (300, 300)).astype(np.float32)
    mapping = matching_map(
        build_histogram(array_feed(source), 1, source.dtype),
        build_histogram(array_feed(reference), 1, reference.dtype),
    )
    difference = np.abs(mapping.apply(source) - match_histograms(source, reference))
    assert np.median(difference) < 0.1 and (difference > 1).mean() < 0.002
    levels = rng.integers(0, 256, (200, 200)).astype(np.uint8)
    hist = build_histogram(array_feed(levels), 1, levels.dtype)
    np.testing.assert_array_equal(matching_map(hist, hist).apply(levels), levels)
