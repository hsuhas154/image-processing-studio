import numpy as np
import pytest
from scipy import ndimage

from ipstudio.core.blocks import BlockOperation, block_grid, process_array


def test_grid_tiles_image_exactly_once():
    blocks = block_grid(100, 70, block_size=32, halo=5)
    cover = np.zeros((100, 70), dtype=int)
    for b in blocks:
        r, c, h, w = b.core_window
        cover[r : r + h, c : c + w] += 1
    assert np.all(cover == 1)
    assert len(blocks) == 4 * 3


def test_halo_is_clipped_at_borders():
    blocks = block_grid(100, 70, block_size=32, halo=5)
    first, last = blocks[0], blocks[-1]
    assert (first.top, first.left, first.bottom, first.right) == (0, 0, 5, 5)
    assert (last.top, last.left, last.bottom, last.right) == (5, 5, 0, 0)
    for b in blocks:
        r, c, h, w = b.read_window
        assert r >= 0 and c >= 0 and r + h <= 100 and c + w <= 70


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("block_size", [17, 64, 500])
def test_blocked_gaussian_equals_whole_image(rng, workers, block_size):
    """With halo >= reach, blocked and whole-image results are identical."""
    image = rng.normal(size=(130, 97, 2))
    sigma, truncate = 2.5, 4.0
    reach = int(truncate * sigma + 0.5)  # scipy's kernel radius

    def blur(a):
        return ndimage.gaussian_filter(
            a, sigma=(sigma, sigma, 0), mode="reflect", truncate=truncate
        )

    expected = blur(image)
    result = process_array(
        image, BlockOperation(blur, halo=reach, name="blur"), block_size=block_size, workers=workers
    )
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_insufficient_halo_breaks_equivalence(rng):
    image = rng.normal(size=(64, 64))
    op = BlockOperation(lambda a: ndimage.uniform_filter(a, 9, mode="reflect"), halo=1)
    result = process_array(image, op, block_size=16)
    assert not np.allclose(result, ndimage.uniform_filter(image, 9, mode="reflect"))


def test_band_count_may_change_and_nodata_is_kept(rng):
    image = rng.uniform(1, 10, size=(40, 30, 3))
    image[5:8, 4:9, :] = 0.0
    op = BlockOperation(lambda a: a.sum(axis=2, keepdims=True) * 2, halo=0, name="sum")
    out = process_array(image, op, block_size=16, nodata=0.0)
    assert out.shape == (40, 30, 1)
    assert np.all(out[5:8, 4:9] == 0.0)
    np.testing.assert_allclose(out[0, 0, 0], image[0, 0].sum() * 2)


def test_operation_must_preserve_size():
    op = BlockOperation(lambda a: a[1:], halo=0, name="crop")
    with pytest.raises(ValueError, match="preserve height and width"):
        process_array(np.ones((10, 10)), op, block_size=5)
    with pytest.raises(ValueError, match="halo"):
        BlockOperation(lambda a: a, halo=-1)
