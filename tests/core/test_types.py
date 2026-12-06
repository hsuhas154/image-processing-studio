import numpy as np
import pytest
from affine import Affine

from ipstudio.core.types import Raster


def make_raster():
    data = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
    return Raster(data, ("red", "green", "blue", "nir"), transform=Affine(6, 0, 100, 0, -6, 200))


def test_basic_properties():
    r = make_raster()
    assert (r.height, r.width, r.n_bands) == (2, 3, 4)
    assert r.resolution == (6.0, 6.0)
    np.testing.assert_array_equal(r.band("nir"), r.data[:, :, 3])
    np.testing.assert_array_equal(r.band(0), r.data[:, :, 0])


def test_select_reorders_and_squeezes():
    r = make_raster()
    fcc = r.select(["nir", "red", "green"])
    assert fcc.band_names == ("nir", "red", "green")
    np.testing.assert_array_equal(fcc.data[:, :, 0], r.data[:, :, 3])
    single = r.select(["blue"])
    assert single.data.ndim == 2 and single.n_bands == 1


def test_band_name_count_and_uniqueness_enforced():
    with pytest.raises(ValueError, match="band name"):
        Raster(np.zeros((2, 2, 3)), ("a", "b"))
    with pytest.raises(ValueError, match="unique"):
        Raster(np.zeros((2, 2, 2)), ("a", "a"))


def test_with_data_keeps_grid():
    r = make_raster()
    doubled = r.with_data(r.data * 2)
    assert doubled.transform == r.transform and doubled.band_names == r.band_names
    with pytest.raises(ValueError, match="spatial grid"):
        r.with_data(np.zeros((4, 4, 4)))
