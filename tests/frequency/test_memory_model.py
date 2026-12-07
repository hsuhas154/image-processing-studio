"""The memory model used for planning must never underestimate the measured peak."""

import tracemalloc

import numpy as np
import pytest

from ipstudio.frequency.frequency_filters import FilterSpec, frequency_memory_model
from ipstudio.frequency.highboost import EmphasisFilter, LaplacianSharpening, enhance
from ipstudio.frequency.notch import NotchFilter

OPERATIONS = {
    "gaussian": FilterSpec("lowpass", "gaussian", 0.05),
    "highboost": EmphasisFilter.highboost("butterworth", 0.05, 2.0),
    "laplacian": LaplacianSharpening(0.5),
    "notch": NotchFilter(((0.0, 0.2),), 0.02),
    "ideal": FilterSpec("lowpass", "ideal", 0.05),  # large padding
}
INPUTS = {
    "gray": ((640, 512), np.uint8, "per_band"),
    "rgb-luminance": ((640, 512, 3), np.uint8, "luminance"),
    "rgb-per-band": ((640, 512, 3), np.uint8, "per_band"),
    "6-band": ((640, 512, 6), np.uint16, "per_band"),
}


@pytest.mark.parametrize("operation", list(OPERATIONS), ids=list(OPERATIONS))
@pytest.mark.parametrize("case", list(INPUTS), ids=list(INPUTS))
def test_model_is_an_upper_bound(rng, operation, case):
    shape, dtype, representation = INPUTS[case]
    image = rng.integers(0, 255, size=shape).astype(dtype)
    op = OPERATIONS[operation]
    pad = op.reach()
    tracemalloc.start()
    tracemalloc.reset_peak()
    out = enhance(image, op.transfer, pad=pad, representation=representation)
    measured = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    del out
    bands = 1 if image.ndim == 2 else image.shape[2]
    estimate = frequency_memory_model(pad).peak_bytes(shape[0], shape[1], bands)
    assert measured <= estimate, f"measured {measured / 1e6:.1f} MB > model {estimate / 1e6:.1f} MB"
