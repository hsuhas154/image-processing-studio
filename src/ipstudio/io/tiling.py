"""Cutting co-located PAN and MS tiles out of a satellite product.

An MS window of ``n x n`` pixels is chosen first; the PAN window of ``(ratio n) x (ratio n)``
pixels is then located through the two files' affine transforms, so the pair covers the same
ground whether the product is map-projected (SPOT 6 ortho) or in sensor geometry with
world-file grids (Pleiades Neo).

Grid alignment
--------------
PAN and MS grids are not necessarily edge-aligned. In the SPOT 6 and Pleiades Neo products
the centre of every MS pixel coincides with the centre of a PAN pixel, so the MS pixel
footprint is shifted by half a PAN pixel relative to an "edge-aligned" ``ratio x ratio`` block.
That residual is unavoidable (no integer PAN window removes it) and matters for
pan-sharpening: interpolating MS onto the PAN grid with the wrong convention shifts colour
relative to PAN detail. It is therefore measured and stored as
``ms_center_offset_pan_px = (dx, dy)``: the position of an MS pixel centre in PAN pixel units,
relative to the centre of its edge-aligned ``ratio x ratio`` PAN block. ``(0, 0)`` means
edge-aligned grids.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from affine import Affine

from ipstudio.core.types import Raster
from ipstudio.io.raster_io import PixelWindow, describe_raster, read_raster, write_geotiff
from ipstudio.io.sensors import SensorSpec, find_band_file

__all__ = [
    "TilePair",
    "center_window",
    "load_tile_pair",
    "ms_center_offset",
    "pan_window_for",
    "random_windows",
    "read_tile_pair",
    "save_tile_pair",
]


@dataclass(frozen=True)
class TilePair:
    """A co-located PAN tile and MS tile with their geometric relationship."""

    pan: Raster
    ms: Raster
    ratio: int
    ms_window: PixelWindow
    pan_window: PixelWindow
    ms_center_offset_pan_px: tuple[float, float]
    sensor: str

    @property
    def nodata_fraction(self) -> float:
        """Fraction of MS pixels where every band equals the nodata value."""
        if self.ms.nodata is None:
            return 0.0
        data = self.ms.data if self.ms.data.ndim == 3 else self.ms.data[:, :, None]
        return float(np.mean(np.all(data == self.ms.nodata, axis=2)))


def pan_window_for(
    ms_window: PixelWindow, ms_transform: Affine, pan_transform: Affine, ratio: int
) -> PixelWindow:
    """Return the PAN pixel window covering the same ground as an MS window.

    The MS window's upper-left corner is mapped to PAN pixel coordinates and rounded to the
    nearest PAN pixel edge; the size is ``ratio`` times the MS size.
    """
    row_off, col_off, height, width = ms_window
    x, y = ms_transform * (col_off, row_off)
    pan_col, pan_row = ~pan_transform * (x, y)
    return (
        math.floor(pan_row + 0.5),
        math.floor(pan_col + 0.5),
        height * ratio,
        width * ratio,
    )


def ms_center_offset(
    pan_transform: Affine, ms_transform: Affine, ratio: int
) -> tuple[float, float]:
    """Offset of the first MS pixel centre from the centre of its edge-aligned PAN block.

    Both transforms must be those of the tiles (window transforms), not of the full scenes.
    """
    x, y = ms_transform * (0.5, 0.5)
    col, row = ~pan_transform * (x, y)
    return (round(col - ratio / 2.0, 6), round(row - ratio / 2.0, 6))


def center_window(ms_height: int, ms_width: int, size: int) -> PixelWindow:
    """Square MS window of ``size`` pixels at the centre of the scene."""
    _check_size(size, ms_height, ms_width)
    return ((ms_height - size) // 2, (ms_width - size) // 2, size, size)


def random_windows(
    ms_height: int, ms_width: int, size: int, count: int, seed: int, margin: int = 0
) -> list[PixelWindow]:
    """Draw ``count`` random square MS windows (fully inside the scene, away from a margin)."""
    _check_size(size + 2 * margin, ms_height, ms_width)
    rng = np.random.default_rng(seed)
    rows = rng.integers(margin, ms_height - size - margin + 1, size=count)
    cols = rng.integers(margin, ms_width - size - margin + 1, size=count)
    return [(int(r), int(c), size, size) for r, c in zip(rows, cols, strict=True)]


def read_tile_pair(
    product_dir: str | Path, sensor_name: str, sensor: SensorSpec, ms_window: PixelWindow
) -> TilePair:
    """Read a co-located PAN/MS tile pair from a product folder.

    Parameters
    ----------
    product_dir : str or Path
        Root of the delivered product (searched recursively with the sensor's patterns).
    sensor_name : str
        Key of the sensor definition (stored as provenance).
    sensor : SensorSpec
        Sensor definition (file patterns, band names, ratio).
    ms_window : tuple of int
        ``(row_off, col_off, height, width)`` on the MS grid.

    Returns
    -------
    TilePair
        PAN and MS tiles (``float64`` in native digital numbers) and their alignment.
    """
    pan_path = find_band_file(product_dir, sensor.pan)
    ms_paths = [find_band_file(product_dir, band_file) for band_file in sensor.ms]
    pan_info = describe_raster(pan_path)
    ms_infos = [describe_raster(p) for p in ms_paths]
    _check_grids(pan_info, ms_infos, sensor.ratio)

    ms_transform = ms_infos[0].transform
    pan_window = pan_window_for(ms_window, ms_transform, pan_info.transform, sensor.ratio)
    attrs = {"sensor": sensor_name}

    ms_parts = [
        read_raster(path, window=ms_window, band_names=band_file.bands, attrs=attrs)
        for path, band_file in zip(ms_paths, sensor.ms, strict=True)
    ]
    ms_data = np.concatenate(
        [p.data if p.data.ndim == 3 else p.data[:, :, None] for p in ms_parts], axis=2
    )
    ms = Raster(
        data=ms_data if ms_data.shape[2] > 1 else ms_data[:, :, 0],
        band_names=tuple(sensor.ms_band_names),
        nodata=sensor.nodata,
        transform=ms_parts[0].transform,
        crs=ms_parts[0].crs,
        source_dtype=ms_parts[0].source_dtype,
        attrs={**attrs, "sources": [str(p) for p in ms_paths]},
    )
    pan = replace(
        read_raster(pan_path, window=pan_window, band_names=sensor.pan.bands, attrs=attrs),
        nodata=sensor.nodata,
    )

    return TilePair(
        pan=pan,
        ms=ms,
        ratio=sensor.ratio,
        ms_window=tuple(int(v) for v in ms_window),
        pan_window=pan_window,
        ms_center_offset_pan_px=ms_center_offset(pan.transform, ms.transform, sensor.ratio),
        sensor=sensor_name,
    )


def save_tile_pair(pair: TilePair, out_dir: str | Path, name: str) -> dict[str, Path]:
    """Write ``<name>_pan.tif``, ``<name>_ms.tif`` and ``<name>.json`` into ``out_dir``."""
    out_dir = Path(out_dir)
    paths = {
        "pan": write_geotiff(out_dir / f"{name}_pan.tif", pair.pan),
        "ms": write_geotiff(out_dir / f"{name}_ms.tif", pair.ms),
        "meta": out_dir / f"{name}.json",
    }
    meta: dict[str, Any] = {
        "name": name,
        "sensor": pair.sensor,
        "ratio": pair.ratio,
        "ms_window": list(pair.ms_window),
        "pan_window": list(pair.pan_window),
        "ms_band_names": list(pair.ms.band_names),
        "ms_center_offset_pan_px": list(pair.ms_center_offset_pan_px),
        "nodata_fraction": pair.nodata_fraction,
        "crs": pair.ms.crs,
        "sources": {"pan": pair.pan.attrs.get("source"), "ms": pair.ms.attrs.get("sources")},
    }
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return paths


def load_tile_pair(out_dir: str | Path, name: str) -> TilePair:
    """Load a tile pair written by :func:`save_tile_pair`."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
    attrs = {"sensor": meta["sensor"], "tile": name}
    pan = read_raster(out_dir / f"{name}_pan.tif", attrs=attrs)
    ms = read_raster(out_dir / f"{name}_ms.tif", band_names=meta["ms_band_names"], attrs=attrs)
    return TilePair(
        pan=pan,
        ms=ms,
        ratio=int(meta["ratio"]),
        ms_window=tuple(meta["ms_window"]),
        pan_window=tuple(meta["pan_window"]),
        ms_center_offset_pan_px=tuple(meta["ms_center_offset_pan_px"]),
        sensor=meta["sensor"],
    )


def _check_size(size: int, height: int, width: int) -> None:
    if size <= 0 or size > height or size > width:
        raise ValueError(f"Window size {size} does not fit in an MS scene of {height} x {width}.")


def _check_grids(pan_info: Any, ms_infos: list[Any], ratio: int) -> None:
    first = ms_infos[0]
    for info in ms_infos[1:]:
        if info.transform != first.transform or (info.height, info.width) != (
            first.height,
            first.width,
        ):
            raise ValueError(
                f"MS files {first.path.name} and {info.path.name} are not on one grid."
            )
    if pan_info.crs != first.crs:
        raise ValueError(f"PAN CRS {pan_info.crs} differs from MS CRS {first.crs}.")
    measured = first.resolution[0] / pan_info.resolution[0]
    if not math.isclose(measured, ratio, rel_tol=1e-6):
        raise ValueError(
            f"MS/PAN resolution ratio is {measured:g}, sensor definition says {ratio}."
        )
