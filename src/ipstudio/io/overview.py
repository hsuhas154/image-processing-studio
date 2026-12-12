"""Whole-scene previews and product discovery.

A preview of a full scene is read *decimated*: GDAL picks the closest reduced-resolution level
stored in the file (JPEG 2000 resolution levels or GeoTIFF overviews) and averages down to the
requested size, so a preview of a 1.4-gigapixel scene takes seconds and a few megabytes. The
preview's transform is scaled accordingly, so a pixel picked on the preview maps back to scene
coordinates.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning

from ipstudio.core.types import Raster
from ipstudio.io.raster_io import open_raster
from ipstudio.io.sensors import BandFile, SensorSpec, find_band_file

__all__ = ["detect_sensor", "discover_products", "read_overview", "scene_overview"]


def read_overview(
    paths: str | Path | Sequence[str | Path],
    max_size: int = 2048,
    *,
    band_names: Sequence[str] | None = None,
    bands: Sequence[Sequence[int]] | None = None,
) -> Raster:
    """Read a decimated preview whose longer side is at most ``max_size`` pixels.

    Parameters
    ----------
    paths : path or sequence of paths
        One raster or several single-grid rasters stacked as bands.
    max_size : int
        Longest side of the preview.
    band_names : sequence of str, optional
        Names of the stacked bands.
    bands : sequence of sequence of int, optional
        1-based band indices per file (all bands when omitted).

    Returns
    -------
    Raster
        Preview with a transform scaled to its own pixel size and ``attrs["decimation"]``.
    """
    paths = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    parts = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        for index, path in enumerate(paths):
            with open_raster(path) as src:
                factor = max(1.0, max(src.height, src.width) / max_size)
                out_h = max(1, math.ceil(src.height / factor))
                out_w = max(1, math.ceil(src.width / factor))
                indexes = list(bands[index]) if bands else list(range(1, src.count + 1))
                data = src.read(
                    indexes, out_shape=(len(indexes), out_h, out_w), resampling=Resampling.average
                )
                parts.append(data.astype(np.float64))
                if index == 0:
                    transform = src.transform * src.transform.scale(
                        src.width / out_w, src.height / out_h
                    )
                    meta = {
                        "crs": src.crs.to_string() if src.crs else None,
                        "nodata": src.nodata,
                        "dtype": src.dtypes[0],
                        "full_shape": (src.height, src.width),
                    }
    stacked = np.concatenate(parts, axis=0)
    names = (
        tuple(band_names)
        if band_names
        else tuple(f"band{i}" for i in range(1, stacked.shape[0] + 1))
    )
    return Raster(
        data=stacked[0] if stacked.shape[0] == 1 else np.moveaxis(stacked, 0, -1),
        band_names=names,
        nodata=meta["nodata"],
        transform=transform,
        crs=meta["crs"],
        source_dtype=meta["dtype"],
        attrs={
            "source": [str(p) for p in paths],
            "full_shape": meta["full_shape"],
            "decimation": meta["full_shape"][0] / stacked.shape[1],
        },
    )


def scene_overview(
    product_dir: str | Path, sensor: SensorSpec, bands: Sequence[str], max_size: int = 2048
) -> Raster:
    """Preview of named bands of a product (from the MS files or the high-resolution files).

    Typical use: the true-colour or false-colour composite of the whole scene.
    """
    for group in (sensor.ms, sensor.high_res_files):
        located = _locate_bands(group, bands)
        if located is not None:
            files = [find_band_file(product_dir, band_file) for band_file, _ in located]
            indexes = [[index] for _, index in located]
            return read_overview(files, max_size, band_names=list(bands), bands=indexes)
    raise ValueError(f"Bands {list(bands)} are not all in one resolution group of the sensor.")


def detect_sensor(product_dir: str | Path, sensors: dict[str, SensorSpec]) -> str | None:
    """Return the key of the first sensor whose file patterns all match exactly one file."""
    for name, sensor in sensors.items():
        try:
            for band_file in (*sensor.ms, *sensor.high_res_files):
                find_band_file(product_dir, band_file)
        except FileNotFoundError:
            continue
        return name
    return None


def discover_products(raw_dir: str | Path, sensors: dict[str, SensorSpec]) -> dict[str, str]:
    """Map every product folder directly under ``raw_dir`` to its detected sensor key."""
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        return {}
    found = {}
    for folder in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        sensor = detect_sensor(folder, sensors)
        if sensor is not None:
            found[folder.name] = sensor
    return found


def _locate_bands(
    files: Sequence[BandFile], bands: Sequence[str]
) -> list[tuple[BandFile, int]] | None:
    """Find ``(file, 1-based index)`` for each named band within one group of files."""
    located = []
    for band in bands:
        match = next(
            ((f, f.bands.index(band) + 1) for f in files if band in f.bands),
            None,
        )
        if match is None:
            return None
        located.append(match)
    return located
