"""Shipped sensor definitions against synthetic Landsat and Sentinel-2 products."""

from pathlib import Path

import numpy as np
import pytest

from ipstudio.io.metadata import reflectance, resolve_radiometry
from ipstudio.io.sensors import load_sensors
from ipstudio.io.tiling import load_tile_pair, read_tile_pair, save_tile_pair

from .products import make_landsat_l1, make_sentinel2

SENSORS = load_sensors(Path(__file__).resolve().parents[2] / "configs" / "sensors.yaml")


def test_landsat_tile_pair(tmp_path, rng):
    product = make_landsat_l1(tmp_path, rng)
    sensor = SENSORS["landsat8_9_oli"]
    pair = read_tile_pair(tmp_path, "landsat8_9_oli", sensor, (5, 6, 10, 12))

    assert pair.ms.band_names == ("coastal", "blue", "green", "red", "nir", "swir1", "swir2")
    assert pair.pan.data.shape == (20, 24) and not pair.has_synthetic_pan
    np.testing.assert_array_equal(pair.ms.band("nir"), product["bands"][5][5:15, 6:18])
    np.testing.assert_array_equal(pair.pan.data, product["pan"][10:30, 12:36])
    assert pair.ms_center_offset_pan_px == (0.0, 0.0)  # Landsat grids are edge-aligned
    assert pair.ms.attrs["radiometry"]["red"] == pytest.approx((8.0e-5, -0.4))
    assert pair.pan.attrs["radiometry"]["pan"] == pytest.approx((1.6e-4, -0.8))


def test_landsat_window_past_short_pan_edge_is_rejected(tmp_path, rng):
    make_landsat_l1(tmp_path, rng, ms_size=(10, 10))
    with pytest.raises(ValueError, match="exceeds"):
        read_tile_pair(tmp_path, "landsat8_9_oli", SENSORS["landsat8_9_oli"], (0, 0, 10, 10))


@pytest.mark.parametrize(("level", "key"), [("L1C", "sentinel2_l1c"), ("L2A", "sentinel2_l2a")])
def test_sentinel2_synthetic_pan(tmp_path, rng, level, key):
    product = make_sentinel2(tmp_path, rng, level=level)
    pair = read_tile_pair(tmp_path, key, SENSORS[key], (4, 2, 8, 10))

    assert pair.has_synthetic_pan
    assert pair.hr_bands.band_names == ("blue", "green", "red", "nir")
    assert pair.ms.band_names[0] == "red_edge1" and pair.ms.data.shape == (8, 10, 6)
    expected = np.mean(
        [product["data"][b][8:24, 4:24] for b in ("B02", "B03", "B04", "B08")], axis=0
    )
    np.testing.assert_allclose(pair.pan.data, expected)
    assert pair.ms_center_offset_pan_px == (0.0, 0.0)
    gain, offset = pair.ms.attrs["radiometry"]["swir1"]
    assert (gain, offset) == pytest.approx((1e-4, -0.1))
    np.testing.assert_allclose(reflectance(pair.pan), (expected - 1000.0) / 10000.0, rtol=1e-12)


def test_sentinel2_round_trip_keeps_hr_bands_and_radiometry(tmp_path, rng):
    make_sentinel2(tmp_path / "in", rng)
    pair = read_tile_pair(tmp_path / "in", "s2", SENSORS["sentinel2_l1c"], (0, 0, 8, 8))
    save_tile_pair(pair, tmp_path / "out", "t")
    back = load_tile_pair(tmp_path / "out", "t")
    np.testing.assert_allclose(back.pan.data, pair.pan.data, rtol=1e-6)  # float32 storage
    np.testing.assert_array_equal(back.hr_bands.data, pair.hr_bands.data)
    assert back.ms.attrs["radiometry"] == pair.ms.attrs["radiometry"]
    assert back.pan.attrs["radiometry"]["pan"] == pytest.approx(pair.pan.attrs["radiometry"]["pan"])


def test_sentinel2_old_baseline_without_offsets(tmp_path, rng):
    make_sentinel2(tmp_path, rng, offsets=False)
    coeffs = resolve_radiometry(tmp_path, SENSORS["sentinel2_l1c"])
    assert coeffs["blue"].offset == 0.0 and coeffs["blue"].gain == pytest.approx(1e-4)


def test_discovery_and_whole_scene_preview(tmp_path, rng):
    from ipstudio.io.overview import discover_products, scene_overview

    make_sentinel2(tmp_path / "s2_scene", rng, level="L2A")
    make_landsat_l1(tmp_path / "landsat_scene", rng)
    (tmp_path / "unrelated").mkdir()
    found = discover_products(tmp_path, SENSORS)
    assert found == {"landsat_scene": "landsat8_9_oli", "s2_scene": "sentinel2_l2a"}

    sensor = SENSORS["sentinel2_l2a"]
    preview = scene_overview(tmp_path / "s2_scene", sensor, sensor.true_color, max_size=20)
    assert preview.band_names == ("red", "green", "blue") and max(preview.data.shape[:2]) <= 20
    swir = scene_overview(tmp_path / "s2_scene", sensor, ["swir2", "nir_narrow", "red_edge1"])
    assert swir.data.shape == (30, 32, 3)  # 20 m grid, smaller than max_size
    with pytest.raises(ValueError, match="resolution group"):
        scene_overview(tmp_path / "s2_scene", sensor, ["red", "swir1", "green"])
