from pathlib import Path

import pytest

from ipstudio.core.config import ConfigError
from ipstudio.io.sensors import BandFile, PanSynthesis, SensorSpec, find_band_file, load_sensors

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sensors.yaml"


def test_shipped_sensor_definitions_are_valid():
    sensors = load_sensors(CONFIG)
    assert sensors["spot6_7"].ms_band_names == ["red", "green", "blue", "nir"]
    assert sensors["pleiades_neo"].ms_band_names[3:] == ["nir", "red_edge", "deep_blue"]
    assert {name: s.ratio for name, s in sensors.items()} == {
        "spot6_7": 4,
        "pleiades_neo": 4,
        "landsat8_9_oli": 2,
        "landsat7_etm": 2,
        "sentinel2_l1c": 2,
        "sentinel2_l2a": 2,
    }
    assert not sensors["sentinel2_l2a"].has_native_pan
    assert sensors["sentinel2_l2a"].high_res_band_names == ["blue", "green", "red", "nir"]


def test_composite_bands_must_exist(tmp_path):
    bad = tmp_path / "s.yaml"
    bad.write_text(
        "sensors:\n  x:\n    description: d\n    pan: {pattern: p, bands: [pan]}\n"
        "    ms: [{pattern: m, bands: [red, green]}]\n    ratio: 4\n    pan_resolution_m: 1\n"
        "    ms_resolution_m: 4\n    true_color: [red, green, blue]\n"
        "    false_color: [red, green, red]\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="blue"):
        load_sensors(bad)


def test_find_band_file(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    target = tmp_path / "a" / "b" / "IMG_X_P.JP2"
    target.write_bytes(b"")
    assert find_band_file(tmp_path, BandFile("**/IMG_*_P.JP2", ["pan"])) == target
    with pytest.raises(FileNotFoundError, match="found 0"):
        find_band_file(tmp_path, BandFile("**/none.JP2", ["pan"]))


def test_spec_rules():
    pan = BandFile("p", ["pan"])
    ms = [BandFile("m", ["red", "green", "blue", "nir"])]
    common = dict(
        description="d",
        ms=ms,
        ratio=4,
        pan_resolution_m=1.0,
        ms_resolution_m=4.0,
        true_color=("red", "green", "blue"),
        false_color=("nir", "red", "green"),
    )
    with pytest.raises(ConfigError, match="exactly one"):
        SensorSpec(**common)
    with pytest.raises(ConfigError, match="disagrees"):
        SensorSpec(**{**common, "ms_resolution_m": 6.0}, pan=pan)
    with pytest.raises(ConfigError, match="Unknown band"):
        BandFile("x", ["infrared"])
    with pytest.raises(ConfigError, match="same length"):
        BandFile("x", ["red"], ids=["1", "2"])
    with pytest.raises(ConfigError, match="weights"):
        PanSynthesis([BandFile("x", ["red", "nir"])], weights=[1.0])
