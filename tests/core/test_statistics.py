import numpy as np
import pytest

from ipstudio.core.statistics import HistogramAccumulator, MomentsAccumulator


def blocks_of(image, size):
    for r in range(0, image.shape[0], size):
        for c in range(0, image.shape[1], size):
            yield image[r : r + size, c : c + size]


def test_exact_uint16_percentiles_match_numpy(rng):
    image = rng.integers(0, 4096, size=(123, 77, 2)).astype(float)
    acc = HistogramAccumulator(2)
    for block in blocks_of(image, 20):
        acc.update(block)
    q = [0, 2, 50, 98, 100]
    expected = np.percentile(image.reshape(-1, 2), q, axis=0, method="lower").T
    np.testing.assert_array_equal(acc.percentiles(q), expected)
    assert acc.cdf()[:, -1].tolist() == [1.0, 1.0]


def test_histogram_ignores_nodata_and_merges(rng):
    image = rng.integers(1, 100, size=(50, 50)).astype(float)
    image[:10] = 0
    a = HistogramAccumulator(1, (0, 128), 128, nodata=0)
    b = HistogramAccumulator(1, (0, 128), 128, nodata=0)
    a.update(image[:25])
    b.update(image[25:])
    a.merge(b)
    assert a.total[0] == 40 * 50 and a.counts[0, 0] == 0
    with pytest.raises(ValueError, match="share range"):
        a.merge(HistogramAccumulator(1, (0, 256), 128))


def test_streaming_moments_match_numpy(rng):
    image = rng.normal(5000, 300, size=(201, 99, 3))
    image[..., 1] += 0.5 * image[..., 0]
    acc = MomentsAccumulator(3)
    for block in blocks_of(image, 37):
        acc.update(block)
    pixels = image.reshape(-1, 3)
    np.testing.assert_allclose(acc.mean, pixels.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(acc.covariance, np.cov(pixels.T, bias=True), rtol=1e-9)
    np.testing.assert_array_equal(acc.minimum, pixels.min(axis=0))
    assert acc.count == pixels.shape[0]


def test_moments_merge_and_nodata(rng):
    image = rng.normal(size=(60, 40, 2)) + 10
    image[:6] = -1
    left, right = MomentsAccumulator(2, nodata=-1), MomentsAccumulator(2, nodata=-1)
    left.update(image[:30])
    right.update(image[30:])
    left.merge(right)
    valid = image[6:].reshape(-1, 2)
    np.testing.assert_allclose(left.mean, valid.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(left.std, valid.std(axis=0), rtol=1e-10)
