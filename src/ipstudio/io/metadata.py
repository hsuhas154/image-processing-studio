"""Per-band radiometric coefficients from product metadata.

Every band gets ``reflectance = gain * DN + offset``. Where the coefficients come from depends
on the product:

* ``fixed``: one gain and offset for every band (Airbus SPOT and Pleiades products store
  reflectance x 10000, so ``gain = 1e-4``).
* ``landsat_mtl``: Landsat Collection 2 Level-1 ``*_MTL.txt`` lists
  ``REFLECTANCE_MULT_BAND_n`` and ``REFLECTANCE_ADD_BAND_n`` for every reflective band.
* ``sentinel2_mtd``: Sentinel-2 ``MTD_MSIL1C.xml`` / ``MTD_MSIL2A.xml`` gives the
  quantification value ``Q`` and, from processing baseline 04.00 onwards, a per-band additive
  offset ``A`` (``-1000``): ``reflectance = (DN + A) / Q``.

Coefficients matter for physically meaningful indices (NDVI) and for comparing sensors; most
image-processing operations run directly on digital numbers.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ipstudio.core.types import Raster
from ipstudio.io.sensors import BandFile, Radiometry, SensorSpec

__all__ = ["BandRadiometry", "reflectance", "resolve_radiometry"]

#: Sentinel-2 ``band_id`` attribute index to band identifier.
SENTINEL2_BAND_IDS = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
)  # fmt: skip

_DEFAULT_PATTERNS = {
    "landsat_mtl": "**/*_MTL.txt",
    "sentinel2_mtd": "**/MTD_MSIL*.xml",
}


@dataclass(frozen=True)
class BandRadiometry:
    """Linear DN-to-reflectance coefficients of one band."""

    gain: float
    offset: float


def resolve_radiometry(product_dir: str | Path, sensor: SensorSpec) -> dict[str, BandRadiometry]:
    """Return coefficients for every MS and high-resolution band of a product, by band name."""
    files = [*sensor.ms, *sensor.high_res_files]
    spec = sensor.radiometry
    fallback = BandRadiometry(spec.gain, spec.offset)
    if spec.method == "fixed":
        return {band: fallback for f in files for band in f.bands}

    metadata_file = _find_metadata(Path(product_dir), spec)
    if spec.method == "landsat_mtl":
        table = _read_landsat_mtl(metadata_file)
    else:
        table = _read_sentinel2_mtd(metadata_file)
    return _assign(files, table, fallback)


def reflectance(raster: Raster) -> np.ndarray:
    """Convert a raster's digital numbers to reflectance using ``raster.attrs["radiometry"]``.

    Nodata pixels (all bands equal to ``raster.nodata``) are returned as 0.
    """
    coefficients = raster.attrs.get("radiometry")
    if not coefficients:
        raise ValueError("Raster has no radiometric coefficients in attrs['radiometry'].")
    data = raster.data if raster.data.ndim == 3 else raster.data[:, :, None]
    try:
        gains = np.array([coefficients[b][0] for b in raster.band_names])
        offsets = np.array([coefficients[b][1] for b in raster.band_names])
    except KeyError as exc:
        raise ValueError(f"No radiometric coefficients for band {exc}.") from None
    out = data * gains + offsets
    if raster.nodata is not None:
        out[np.all(data == raster.nodata, axis=2)] = 0.0
    return out if raster.data.ndim == 3 else out[:, :, 0]


def _find_metadata(product_dir: Path, spec: Radiometry) -> Path:
    pattern = spec.metadata_pattern or _DEFAULT_PATTERNS[spec.method]
    matches = sorted(p for p in product_dir.glob(pattern) if p.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one metadata file matching '{pattern}' under {product_dir}; "
            f"found {len(matches)}."
        )
    return matches[0]


def _read_landsat_mtl(path: Path) -> dict[str, BandRadiometry]:
    """Parse ``REFLECTANCE_MULT_BAND_n`` / ``REFLECTANCE_ADD_BAND_n`` into ``{"n": coeffs}``."""
    text = path.read_text(encoding="utf-8", errors="replace")
    pattern = r"^\s*REFLECTANCE_{kind}_BAND_(\w+)\s*=\s*([-+0-9.Ee]+)"
    mult = {k: float(v) for k, v in re.findall(pattern.format(kind="MULT"), text, re.MULTILINE)}
    add = {k: float(v) for k, v in re.findall(pattern.format(kind="ADD"), text, re.MULTILINE)}
    if not mult:
        raise ValueError(f"{path}: no REFLECTANCE_MULT_BAND entries found.")
    return {band: BandRadiometry(mult[band], add.get(band, 0.0)) for band in mult}


def _read_sentinel2_mtd(path: Path) -> dict[str, BandRadiometry]:
    """Parse quantification value and per-band offsets into ``{"B04": coeffs, ...}``."""
    root = ET.parse(path).getroot()  # local product file, not untrusted network input
    quantification = None
    offsets: dict[str, float] = {}
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag in ("QUANTIFICATION_VALUE", "BOA_QUANTIFICATION_VALUE") and element.text:
            quantification = float(element.text)
        elif tag in ("RADIO_ADD_OFFSET", "BOA_ADD_OFFSET") and element.text:
            index = int(element.attrib["band_id"])
            offsets[SENTINEL2_BAND_IDS[index]] = float(element.text)
    if not quantification:
        raise ValueError(f"{path}: no quantification value found.")
    return {
        band: BandRadiometry(1.0 / quantification, offsets.get(band, 0.0) / quantification)
        for band in SENTINEL2_BAND_IDS
    }


def _assign(
    files: list[BandFile], table: dict[str, BandRadiometry], fallback: BandRadiometry
) -> dict[str, BandRadiometry]:
    result: dict[str, BandRadiometry] = {}
    for band_file in files:
        ids = band_file.ids or [None] * len(band_file.bands)
        for band, band_id in zip(band_file.bands, ids, strict=True):
            result[band] = table.get(band_id, fallback) if band_id is not None else fallback
    return result
