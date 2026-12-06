import numpy as np
import pytest

from ipstudio.core.types import Raster
from ipstudio.io.metadata import reflectance, resolve_radiometry
from ipstudio.io.sensors import BandFile, Radiometry, SensorSpec


def spec(radiometry):
    return SensorSpec(
        description="t",
        pan=BandFile("p", ["pan"], ids=["8"]),
        ms=[BandFile("m", ["red", "nir"], ids=["4", "5"])],
        ratio=2,
        pan_resolution_m=15.0,
        ms_resolution_m=30.0,
        true_color=("red", "red", "nir"),
        false_color=("nir", "red", "red"),
        radiometry=radiometry,
    )


def test_fixed_radiometry_applies_to_every_band(tmp_path):
    coeffs = resolve_radiometry(tmp_path, spec(Radiometry(gain=1e-4)))
    assert set(coeffs) == {"red", "nir", "pan"} and coeffs["nir"].gain == 1e-4


def test_landsat_mtl_missing_band_falls_back(tmp_path):
    (tmp_path / "X_MTL.txt").write_text(
        "REFLECTANCE_MULT_BAND_4 = 2.0E-05\nREFLECTANCE_ADD_BAND_4 = -0.1\n", encoding="utf-8"
    )
    coeffs = resolve_radiometry(tmp_path, spec(Radiometry(method="landsat_mtl", gain=7.0)))
    assert coeffs["red"].gain == pytest.approx(2e-5) and coeffs["red"].offset == -0.1
    assert coeffs["nir"].gain == 7.0  # not listed, fixed fallback


def test_missing_metadata_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="found 0"):
        resolve_radiometry(tmp_path, spec(Radiometry(method="landsat_mtl")))


def test_reflectance_conversion_and_nodata():
    data = np.array([[[0.0, 0.0], [2000.0, 4000.0]]])
    raster = Raster(
        data,
        ("red", "nir"),
        nodata=0.0,
        attrs={"radiometry": {"red": (1e-4, -0.1), "nir": (1e-4, 0.0)}},
    )
    out = reflectance(raster)
    np.testing.assert_allclose(out[0, 1], [0.1, 0.4])
    np.testing.assert_array_equal(out[0, 0], [0.0, 0.0])
    with pytest.raises(ValueError, match="no radiometric"):
        reflectance(Raster(data, ("red", "nir")))
