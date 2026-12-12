import numpy as np
import pytest
from affine import Affine

from ipstudio.core.types import Raster
from ipstudio.io.raster_io import write_geotiff
from ipstudio.io.sensors import BandFile, Radiometry, SensorSpec
from ipstudio.io.tiling import (
    center_window,
    load_tile_pair,
    ms_center_offset,
    pan_window_for,
    random_windows,
    read_tile_pair,
    save_tile_pair,
)

X0, Y0 = 657069.0, 4837557.0
MS_T = Affine(6.0, 0, X0, 0, -6.0, Y0)
# PAN origin shifted by 1.5 PAN pixels, so MS and PAN pixel centres coincide (as in Pleiades Neo).
PAN_T = Affine(1.5, 0, X0 + 2.25, 0, -1.5, Y0 - 2.25)

SENSOR = SensorSpec(
    description="synthetic",
    pan=BandFile("**/*_P.tif", ["pan"]),
    ms=[BandFile("**/*_RGB.tif", ["red", "green", "blue"]), BandFile("**/*_N.tif", ["nir"])],
    ratio=4,
    pan_resolution_m=1.5,
    ms_resolution_m=6.0,
    radiometry=Radiometry(gain=1e-4),
    true_color=("red", "green", "blue"),
    false_color=("nir", "red", "green"),
    nodata=0.0,
)


@pytest.fixture
def product(tmp_path, rng):
    ms = rng.integers(1, 4000, size=(64, 48, 4)).astype(float)
    write_geotiff(
        tmp_path / "IMG" / "x_RGB.tif",
        Raster(
            ms[:, :, :3], ("r", "g", "b"), transform=MS_T, crs="EPSG:32631", source_dtype="uint16"
        ),
    )
    write_geotiff(
        tmp_path / "IMG" / "x_N.tif",
        Raster(ms[:, :, 3], ("n",), transform=MS_T, crs="EPSG:32631", source_dtype="uint16"),
    )
    pan = rng.integers(1, 4000, size=(255, 191)).astype(float)
    write_geotiff(
        tmp_path / "IMG" / "x_P.tif",
        Raster(pan, ("p",), transform=PAN_T, crs="EPSG:32631", source_dtype="uint16"),
    )
    return tmp_path, ms, pan


def test_pan_window_and_offset_for_center_aligned_grids():
    assert pan_window_for((10, 20, 8, 8), MS_T, PAN_T, 4) == (39, 79, 32, 32)
    tile_ms_t = MS_T * Affine.translation(20, 10)
    tile_pan_t = PAN_T * Affine.translation(79, 39)
    assert ms_center_offset(tile_pan_t, tile_ms_t, 4) == (-0.5, -0.5)


def test_edge_aligned_grids_have_zero_offset():
    pan_t = Affine(1.5, 0, X0, 0, -1.5, Y0)
    assert pan_window_for((3, 5, 4, 4), MS_T, pan_t, 4) == (12, 20, 16, 16)
    assert ms_center_offset(pan_t, MS_T, 4) == (0.0, 0.0)


def test_read_save_load_round_trip(product, tmp_path):
    root, ms, pan = product
    pair = read_tile_pair(root, "synthetic", SENSOR, (10, 20, 8, 8))
    assert pair.ms.band_names == ("red", "green", "blue", "nir")
    np.testing.assert_array_equal(pair.ms.data, ms[10:18, 20:28])
    np.testing.assert_array_equal(pair.pan.data, pan[39:71, 79:111])
    assert pair.ms_center_offset_pan_px == (-0.5, -0.5) and pair.nodata_fraction == 0.0
    save_tile_pair(pair, tmp_path / "out", "t")
    back = load_tile_pair(tmp_path / "out", "t")
    np.testing.assert_array_equal(back.pan.data, pair.pan.data)
    assert back.ms.band_names == pair.ms.band_names and back.pan_window == pair.pan_window


def test_ratio_mismatch_rejected(product):
    root, _, _ = product
    wrong = SensorSpec(**{**SENSOR.__dict__, "ratio": 2, "ms_resolution_m": 3.0})
    with pytest.raises(ValueError, match="ratio"):
        read_tile_pair(root, "synthetic", wrong, (0, 0, 4, 4))


def test_window_generators():
    assert center_window(100, 80, 20) == (40, 30, 20, 20)
    windows = random_windows(100, 80, 16, 5, seed=1, margin=4)
    assert windows == random_windows(100, 80, 16, 5, seed=1, margin=4)
    assert all(4 <= r <= 100 - 16 - 4 and 4 <= c <= 80 - 16 - 4 for r, c, _, _ in windows)
    with pytest.raises(ValueError, match="does not fit"):
        center_window(10, 10, 11)
