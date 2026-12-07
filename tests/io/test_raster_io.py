import numpy as np
import pytest
from affine import Affine

from ipstudio.core.types import Raster
from ipstudio.io.raster_io import describe_raster, read_raster, write_geotiff


@pytest.fixture
def geotiff(tmp_path, rng):
    data = rng.integers(1, 4096, size=(40, 30, 4)).astype(float)
    raster = Raster(
        data,
        ("red", "green", "blue", "nir"),
        nodata=0.0,
        transform=Affine(6.0, 0, 657069.0, 0, -6.0, 4837557.0),
        crs="EPSG:32631",
        source_dtype="uint16",
    )
    return write_geotiff(tmp_path / "ms.tif", raster), raster


def test_full_read_round_trip(geotiff):
    path, original = geotiff
    back = read_raster(path)
    np.testing.assert_array_equal(back.data, original.data)
    assert back.band_names == original.band_names
    assert back.crs == "EPSG:32631" and back.source_dtype == "uint16" and back.nodata == 0.0


def test_window_read_has_window_transform(geotiff):
    path, original = geotiff
    tile = read_raster(path, window=(10, 5, 8, 6), bands=[4, 1])
    np.testing.assert_array_equal(tile.data[:, :, 0], original.data[10:18, 5:11, 3])
    assert tile.band_names == ("nir", "red")
    assert tile.transform.c == 657069.0 + 5 * 6.0 and tile.transform.f == 4837557.0 - 10 * 6.0


def test_single_band_is_2d_and_info(geotiff):
    path, _ = geotiff
    assert read_raster(path, bands=[2]).data.ndim == 2
    info = describe_raster(path)
    assert (info.height, info.width, info.count, info.resolution) == (40, 30, 4, (6.0, 6.0))


def test_window_bounds_checked(geotiff):
    path, _ = geotiff
    with pytest.raises(ValueError, match="exceeds"):
        read_raster(path, window=(35, 0, 10, 10))


def test_integer_cast_clips(tmp_path):
    raster = Raster(np.array([[-5.0, 70000.0]]), ("pan",), source_dtype="uint16")
    back = read_raster(write_geotiff(tmp_path / "c.tif", raster))
    assert back.data.tolist() == [[0.0, 65535.0]]


def test_geotiff_bytes_round_trip(geotiff):
    from ipstudio.io.raster_io import geotiff_bytes, read_raster_bytes

    _, original = geotiff
    back = read_raster_bytes(geotiff_bytes(original, "uint16"))
    np.testing.assert_array_equal(back.data, original.data)
    assert back.band_names == original.band_names and back.crs == "EPSG:32631"
