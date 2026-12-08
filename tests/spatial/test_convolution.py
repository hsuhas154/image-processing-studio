import numpy as np
import pytest
import scipy.ndimage as ndi

from ipstudio.core.blocks import ArraySink, ArraySource, process_blocks
from ipstudio.spatial.convolution import (
    MODES,
    convolve,
    correlate,
    kernel_operation,
    separable_factors,
)

SCIPY_MODES = {"symmetric": "reflect", "reflect": "mirror", "edge": "nearest", "wrap": "wrap"}
SCIPY_MODES["constant"] = "constant"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["direct", "fft"])
def test_correlation_matches_scipy_in_every_mode(rng, mode, method):
    image = rng.normal(size=(61, 83))
    kernel = rng.normal(size=(7, 5))  # asymmetric, non-separable
    expected = ndi.correlate(image, kernel, mode=SCIPY_MODES[mode])
    np.testing.assert_allclose(
        correlate(image, kernel, mode=mode, method=method), expected, atol=1e-11
    )


def test_convolution_rotates_the_kernel(rng):
    image = rng.normal(size=(40, 50))
    sobel = np.array([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    np.testing.assert_allclose(
        convolve(image, sobel), ndi.convolve(image, sobel, mode="reflect"), atol=1e-12
    )
    np.testing.assert_allclose(convolve(image, sobel), -correlate(image, sobel), atol=1e-12)


def test_separable_path(rng):
    column, row = rng.normal(size=5), rng.normal(size=9)
    kernel = np.outer(column, row)
    c, r = separable_factors(kernel)
    np.testing.assert_allclose(np.outer(c, r), kernel, atol=1e-12)
    assert separable_factors(rng.normal(size=(5, 5))) is None
    image = rng.normal(size=(64, 70, 2))
    np.testing.assert_allclose(
        correlate(image, kernel, method="separable"),
        correlate(image, kernel, method="direct"),
        atol=1e-11,
    )
    with pytest.raises(ValueError, match="not separable"):
        correlate(image, rng.normal(size=(3, 3)), method="separable")


def test_validation(rng):
    with pytest.raises(ValueError, match="odd"):
        correlate(rng.normal(size=(8, 8)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="mode"):
        correlate(rng.normal(size=(8, 8)), np.ones((3, 3)), mode="nearest")


def test_blocked_equals_whole(rng):
    image = rng.normal(size=(300, 260))
    kernel = rng.normal(size=(9, 9))
    operation = kernel_operation(kernel)
    assert operation.halo == 4
    sink = ArraySink(*image.shape)
    process_blocks(ArraySource(image), operation, sink, block_size=64)
    np.testing.assert_allclose(sink.result, correlate(image, kernel), atol=1e-10)
