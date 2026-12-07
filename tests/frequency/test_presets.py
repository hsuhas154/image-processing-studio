import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from ipstudio.core.blocks import process_array
from ipstudio.core.config import ConfigError
from ipstudio.core.provenance import git_revision, provenance
from ipstudio.core.types import Raster
from ipstudio.frequency.frequency_filters import FilterSpec
from ipstudio.frequency.highboost import EmphasisFilter, LaplacianSharpening, enhance
from ipstudio.frequency.notch import NotchFilter
from ipstudio.frequency.presets import (
    FrequencyPreset,
    load_fft_settings,
    load_presets,
    to_block_operation,
)
from ipstudio.io.raster_io import read_raster, write_geotiff

REPO = Path(__file__).resolve().parents[2]


def test_shipped_presets_and_settings_are_valid():
    presets = load_presets(REPO / "configs" / "filters.yaml")
    built = {name: p.build() for name, p in presets.items()}
    assert isinstance(built["highboost_gaussian"], EmphasisFilter)
    assert isinstance(built["laplacian_sharpen"], LaplacianSharpening)
    assert built["butterworth_bandreject"].kind == "bandreject"
    for operation in built.values():
        h = operation.transfer((32, 32))
        assert h.shape == (32, 32) and operation.reach() >= 1
    settings = load_fft_settings(REPO / "configs" / "fft.yaml")
    assert settings.representation == "luminance" and settings.tolerance == 1e-3


def test_preset_validation(tmp_path):
    with pytest.raises(ConfigError, match="cutoff"):
        FrequencyPreset(type="filter", kind="lowpass").build()
    with pytest.raises(ConfigError, match="centers"):
        FrequencyPreset(type="notch", radius=0.02).build()
    notch = FrequencyPreset(type="notch", radius=0.02, centers=[(0.0, 0.25)]).build()
    assert isinstance(notch, NotchFilter)
    bad = tmp_path / "f.yaml"
    bad.write_text("presets:\n  x: {type: highboost, cutoff: 0.1, boost: 0.5}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"presets\.x"):
        load_presets(bad)


@pytest.mark.parametrize(
    "operation",
    [
        FilterSpec("highpass", "gaussian", 0.06),
        EmphasisFilter.highboost("butterworth", 0.05, 2.5),
        LaplacianSharpening(0.4),
    ],
    ids=["filter", "highboost", "laplacian"],
)
def test_generic_block_operation_matches_whole_image(rng, operation):
    image = rng.uniform(0, 255, size=(200, 170, 3))
    op = to_block_operation(operation, representation="luminance")
    whole = enhance(image, operation.transfer, pad=op.halo, representation="luminance")
    blocked = process_array(image, op, block_size=64, workers=2)
    assert np.abs(blocked - whole).max() <= 2e-3 * np.abs(whole).max()


def test_provenance_fields():
    record = provenance(step="x")
    assert record["step"] == "x" and record["ipstudio_version"]
    assert record["git_revision"] == git_revision()


def test_filter_scene_script_end_to_end(tmp_path, rng):
    data = rng.uniform(100, 4000, size=(150, 120, 2))
    transform = Affine(6.0, 0, 657069.0, 0, -6.0, 4837557.0)
    src = write_geotiff(
        tmp_path / "in.tif",
        Raster(data, ("red", "nir"), transform=transform, crs="EPSG:32631", source_dtype="uint16"),
    )
    out = tmp_path / "out.tif"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "filter_scene.py"),
            "--input",
            str(src),
            "--preset",
            "gaussian_lowpass",
            "--out",
            str(out),
            "--block-size",
            "64",
            "--workers",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    filtered = read_raster(out)
    assert filtered.data.shape == data.shape and filtered.transform == transform
    assert filtered.band_names == ("band1", "band2") and filtered.source_dtype == "float32"
    assert filtered.data.std() < np.round(data).std()  # low-pass smooths
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["preset_name"] == "gaussian_lowpass" and record["reach_pixels"] > 0
