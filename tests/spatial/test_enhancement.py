import numpy as np
import pytest

from ipstudio.core.blocks import ArraySink, ArraySource, process_blocks
from ipstudio.spatial.enhancement import (
    gamma_correct,
    linear,
    log_transform,
    percentile_range,
    point_operation,
    stretch,
)
from ipstudio.spatial.histogram import array_feed
from ipstudio.visualization.display import linear_stretch, percentile_stretch


def test_linear_and_stretch():
    ramp = np.linspace(0, 100, 11)[None, :]  # a one-row image
    np.testing.assert_allclose(linear(ramp, gain=2.0, offset=-5.0), 2 * ramp - 5)
    np.testing.assert_allclose(stretch(ramp, 20, 70), np.clip((ramp - 20) / 50, 0, 1))
    rgb = np.stack([ramp, ramp * 2, ramp], axis=2)  # (1, 11, 3)
    per_band = stretch(rgb, np.array([0, 0, 50]), np.array([100, 200, 60]))
    np.testing.assert_allclose(per_band[0, :, 0], ramp[0] / 100)
    np.testing.assert_allclose(per_band[0, :, 1], ramp[0] / 100)
    assert per_band[0, -1, 2] == 1.0 and per_band[0, 0, 2] == 0.0
    np.testing.assert_array_equal(linear_stretch(rgb, 0, 100), stretch(rgb, 0, 100))


def test_gamma_and_log():
    r = np.linspace(0, 1, 101)[None, :]
    np.testing.assert_allclose(gamma_correct(r, 1.0), r)
    brighter = gamma_correct(r, 0.5)
    assert brighter[0, 0] == 0 and brighter[0, -1] == 1 and np.all(brighter[0, 1:-1] > r[0, 1:-1])
    assert np.all(np.diff(gamma_correct(r, 2.2)) >= 0)
    with pytest.raises(ValueError):
        gamma_correct(r, 0)
    spectrum = np.array([[0.0, 9.0, 99.0, 9999.0]])
    compressed = log_transform(spectrum)
    np.testing.assert_allclose(compressed, np.log1p(spectrum) / np.log(10000.0))
    assert compressed[0, 0] == 0 and compressed[0, -1] == 1
    np.testing.assert_array_equal(log_transform(np.zeros((2, 3))), np.zeros((2, 3)))


def test_streamed_percentiles_are_exact_for_integers(rng):
    image = rng.integers(0, 4096, (300, 400, 2)).astype(np.uint16)
    lows, highs = percentile_range(array_feed(image, rows=37), 2, image.dtype, low=2, high=98)
    for b in range(2):
        expected = np.percentile(image[:, :, b], [2, 98], method="lower")
        assert (lows[b], highs[b]) == tuple(expected)
    pooled = percentile_range(array_feed(image), 2, image.dtype, per_band=False)
    assert pooled[0][0] == pooled[0][1] == np.percentile(image, 2, method="lower")
    # The streamed range drives the same stretch as the in-memory display stretch.
    np.testing.assert_allclose(
        stretch(image, lows, highs),
        percentile_stretch(image, 2, 98, per_band=True),
        atol=2 / 4096,  # numpy's interpolating percentile vs the exact "lower" one
    )
    with pytest.raises(ValueError):
        percentile_range(array_feed(image), 2, image.dtype, low=50, high=10)


def test_point_operation_blockwise(rng):
    image = rng.uniform(0, 1, (300, 250))
    operation = point_operation(lambda b: gamma_correct(b, 0.6), "gamma")
    sink = ArraySink(*image.shape)
    process_blocks(ArraySource(image), operation, sink, block_size=64)
    np.testing.assert_array_equal(sink.result, gamma_correct(image, 0.6))
    assert operation.halo == 0
