from pathlib import Path

import pytest

from ipstudio.core.config import ConfigError
from ipstudio.io.sensors import BandFile, find_band_file, load_sensors

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sensors.yaml"


def test_shipped_sensor_definitions_are_valid():
    sensors = load_sensors(CONFIG)
    assert sensors["spot6"].ms_band_names == ["red", "green", "blue", "nir"]
    assert sensors["pleiades_neo"].ms_band_names[3:] == ["nir", "red_edge", "deep_blue"]
    assert all(s.ratio == 4 for s in sensors.values())


def test_composite_bands_must_exist(tmp_path):
    bad = tmp_path / "s.yaml"
    bad.write_text(
        "sensors:\n  x:\n    description: d\n    pan: {pattern: p, bands: [pan]}\n"
        "    ms: [{pattern: m, bands: [red, green]}]\n    ratio: 4\n    pan_resolution_m: 1\n"
        "    ms_resolution_m: 4\n    reflectance_scale: 1\n    true_color: [red, green, blue]\n"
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
