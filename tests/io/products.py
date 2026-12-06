"""Builders for small synthetic satellite products that follow real file-naming conventions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from affine import Affine

from ipstudio.core.types import Raster
from ipstudio.io.raster_io import write_geotiff

S2_BAND_IDS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)


def _write(path: Path, data: np.ndarray, transform: Affine, crs: str = "EPSG:32643") -> None:
    names = ("b",) if data.ndim == 2 else tuple(f"b{i}" for i in range(data.shape[2]))
    write_geotiff(path, Raster(data, names, transform=transform, crs=crs, source_dtype="uint16"))


def make_landsat_l1(
    root: Path,
    rng: np.random.Generator,
    ms_size: tuple[int, int] = (40, 36),
    prefix: str = "LC09_L1TP_146047_20240315_20240315_02_T1",
) -> dict:
    """Landsat Collection 2 Level-1 layout: one GeoTIFF per band plus an MTL text file.

    The PAN grid shares the MS upper-left corner and is one pixel short of 2x, as in real
    products (PAN size = 2 * MS size - 1).
    """
    folder = root / prefix
    h, w = ms_size
    ms_t = Affine(30.0, 0, 500000.0, 0, -30.0, 2000000.0)
    pan_t = Affine(15.0, 0, 500000.0, 0, -15.0, 2000000.0)
    bands = {}
    for band in range(1, 8):
        bands[band] = rng.integers(7000, 20000, size=(h, w)).astype(float)
        _write(folder / f"{prefix}_B{band}.TIF", bands[band], ms_t)
    pan = rng.integers(7000, 20000, size=(2 * h - 1, 2 * w - 1)).astype(float)
    _write(folder / f"{prefix}_B8.TIF", pan, pan_t)
    lines = ["GROUP = LANDSAT_METADATA_FILE", "  GROUP = LEVEL1_RADIOMETRIC_RESCALING"]
    for band in range(1, 10):
        lines.append(f"    REFLECTANCE_MULT_BAND_{band} = {2.0e-5 * band:.4E}")
        lines.append(f"    REFLECTANCE_ADD_BAND_{band} = {-0.1 * band:.6f}")
    lines += ["  END_GROUP = LEVEL1_RADIOMETRIC_RESCALING", "END_GROUP = LANDSAT_METADATA_FILE"]
    (folder / f"{prefix}_MTL.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"folder": folder, "bands": bands, "pan": pan}


def make_sentinel2(
    root: Path,
    rng: np.random.Generator,
    level: str = "L1C",
    ms_size: tuple[int, int] = (30, 32),
    offsets: bool = True,
) -> dict:
    """Sentinel-2 SAFE layout with 10 m and 20 m bands and an MTD_MSIL1C/2A.xml file.

    Files are GeoTIFF content under the real ``.jp2`` names (GDAL detects the format).
    """
    safe = root / f"S2B_MSI{level}_20240310T050659_N0510_R033_T43QCV_20240310T070521.SAFE"
    img = safe / "GRANULE" / f"{level}_T43QCV_A036615_20240310T051737" / "IMG_DATA"
    stem = "T43QCV_20240310T050659"
    h, w = ms_size
    t10 = Affine(10.0, 0, 300000.0, 0, -10.0, 1900000.0)
    t20 = Affine(20.0, 0, 300000.0, 0, -20.0, 1900000.0)
    data = {}
    for band, transform, shape in (
        *[(b, t10, (2 * h, 2 * w)) for b in ("B02", "B03", "B04", "B08")],
        *[(b, t20, (h, w)) for b in ("B05", "B06", "B07", "B8A", "B11", "B12")],
    ):
        data[band] = rng.integers(1001, 9000, size=shape).astype(float)
        if level == "L1C":
            path = img / f"{stem}_{band}.jp2"
        else:
            res = "10m" if transform is t10 else "20m"
            path = img / f"R{res}" / f"{stem}_{band}_{res}.jp2"
        _write(path, data[band], transform)

    prefix = "" if level == "L1C" else "BOA_"
    offset_xml = ""
    if offsets:
        items = "".join(
            f'<{prefix or "RADIO_"}ADD_OFFSET band_id="{i}">-1000</{prefix or "RADIO_"}ADD_OFFSET>'
            for i in range(len(S2_BAND_IDS))
        )
        offset_xml = f"<Offsets>{items}</Offsets>"
    xml = (
        f'<n1:Level-{level[1:]}_User_Product xmlns:n1="https://psd-14.sentinel2.eo.esa.int">'
        "<n1:General_Info><Product_Image_Characteristics>"
        f'<{prefix}QUANTIFICATION_VALUE unit="none">10000</{prefix}QUANTIFICATION_VALUE>'
        '<AOT_QUANTIFICATION_VALUE unit="none">1000.0</AOT_QUANTIFICATION_VALUE>'
        f"{offset_xml}</Product_Image_Characteristics></n1:General_Info>"
        f"</n1:Level-{level[1:]}_User_Product>"
    )
    (safe / f"MTD_MSI{level}.xml").write_text(xml, encoding="utf-8")
    return {"safe": safe, "data": data}
