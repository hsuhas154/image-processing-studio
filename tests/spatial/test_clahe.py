import cv2
import numpy as np
import pytest

from ipstudio.core.blocks import ArraySink, ArraySource, process_blocks
from ipstudio.frequency.frequency_filters import FilterSpec, apply_transfer
from ipstudio.spatial.clahe import MAX_COUNTERS, build_clahe, clahe, clahe_operation


@pytest.fixture
def scene(rng):
    """Textured 8-bit scene with a bright and a dark half (where local contrast matters)."""
    smooth = apply_transfer(
        rng.normal(size=(512, 512)), FilterSpec("lowpass", "gaussian", 0.03).transfer
    )
    image = 120 + 40 * smooth / np.abs(smooth).max() + rng.normal(size=(512, 512)) * 6
    image[:, :256] *= 0.4  # a dark half
    return np.clip(image, 0, 255).astype(np.uint8)


@pytest.mark.parametrize(("grid", "clip"), [(8, 2.0), (16, 3.0), (4, 1.0)])
def test_matches_opencv(scene, grid, clip):
    reference = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(scene)
    ours = clahe(scene, tile=512 // grid, clip_limit=clip) * 255
    difference = np.abs(ours - reference)
    assert difference.max() <= 1.0 + 1e-9  # rounding of OpenCV's 8-bit output
    assert difference.mean() < 0.5


def test_one_unclipped_tile_is_global_equalization(scene):
    mapping = build_clahe(scene, tile=1024, clip_limit=0)  # one tile covers the image
    assert mapping.luts.shape == (1, 1, 256)
    counts = np.bincount(scene.ravel(), minlength=256)
    expected = (np.cumsum(counts) / scene.size)[scene]
    np.testing.assert_allclose(mapping.apply(scene), expected, atol=1e-12)


def test_clipping_limits_contrast_gain(scene):
    flat = np.full((256, 256), 100, dtype=np.uint8) + (np.arange(256) % 3 == 0)[None, :]
    unlimited = clahe(flat, tile=64, clip_limit=0)
    limited = clahe(flat, tile=64, clip_limit=2.0)
    # Two grey levels holding 2/3 and 1/3 of the pixels. Without a limit they are pushed to
    # 2/3 and 1 (a third of the range apart); with clip limit 2 barely moved, as in OpenCV.
    assert np.ptp(unlimited) > 0.3 and np.ptp(limited) < 0.05
    opencv = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(flat)
    assert np.abs(limited * 255 - opencv).max() <= 1.0


def test_streamed_and_blocked_equal_whole(scene, rng):
    sixteen = (scene.astype(np.uint16) * 16 + rng.integers(0, 16, scene.shape)).astype(np.uint16)
    whole = build_clahe(sixteen, tile=96)
    streamed = build_clahe(ArraySource(sixteen), tile=96, block=100)  # blocks cut across tiles
    np.testing.assert_array_equal(whole.luts, streamed.luts)
    sink = ArraySink(*sixteen.shape)
    process_blocks(
        ArraySource(sixteen.astype(np.float64)), clahe_operation([whole]), sink, block_size=128
    )
    np.testing.assert_allclose(sink.result, whole.apply(sixteen), atol=1e-12)
    assert sink.result.min() >= 0.0 and sink.result.max() <= 1.0


def test_nodata_and_limits(scene):
    with_hole = scene.astype(np.float64)
    with_hole[:64, :64] = -1.0
    mapping = build_clahe(with_hole, tile=64, nodata=-1.0)
    assert mapping.low >= 0.0  # nodata left out of the value range


class _HugeSource:
    """A 40000 x 40000 8-bit raster that is never read (the size check comes first)."""

    shape = (40_000, 40_000)
    dtype = np.dtype(np.uint8)

    def read(self, window):
        raise AssertionError("read before the size check")


def test_too_many_tiles_is_refused():
    with pytest.raises(ValueError, match="counters"):
        build_clahe(_HugeSource(), tile=8)  # 25 million tiles x 256 bins
    assert MAX_COUNTERS > (40_000 // 512) ** 2 * 256  # 512 px tiles would be fine
