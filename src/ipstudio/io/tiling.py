"""Cutting co-located high-resolution (PAN) and multispectral (MS) tiles out of a product.

An MS window of ``n x n`` pixels is chosen first; the PAN window of ``(ratio n) x (ratio n)``
pixels is then located through the files' affine transforms, so the pair covers the same
ground whether the product is map-projected (SPOT ortho, Landsat, Sentinel-2) or in sensor
geometry with world-file grids (Pleiades Neo).

For sensors without a panchromatic band (Sentinel-2) the high-resolution bands are read on the
PAN grid, kept as ``hr_bands`` and combined into a synthetic PAN (see
:class:`~ipstudio.io.sensors.PanSynthesis`).

Grid alignment
--------------
PAN and MS grids are not necessarily edge-aligned. In Pleiades Neo products the centre of every
MS pixel coincides with the centre of a PAN pixel, so the MS pixel footprint is shifted by half a
PAN pixel relative to an edge-aligned ``ratio x ratio`` block; so it is in Landsat products. SPOT
6/7 (read with its world files, see :func:`~ipstudio.io.raster_io.open_raster`) and Sentinel-2
grids share their upper-left corner and are edge-aligned. The residual is stored as
``ms_center_offset_pan_px = (dx, dy)``: the position of an MS pixel centre in PAN pixel units,
relative to the centre of its edge-aligned PAN block. ``(0, 0)`` means edge-aligned grids.
Pan-sharpening uses it to interpolate MS onto the PAN grid without a spatial shift.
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
from ipstudio.io.metadata import BandRadiometry, resolve_radiometry
from ipstudio.io.raster_io import (
    PixelWindow,
    RasterInfo,
    describe_raster,
    read_raster,
    write_geotiff,
)
from ipstudio.io.sensors import BandFile, SensorSpec, find_band_file

__all__ = [
    "TilePair",
    "center_window",
    "load_tile_pair",
    "ms_center_offset",
    "pan_window_for",
    "random_windows",
    "read_tile_pair",
    "save_tile_pair",
    "synthesize_pan",
]


@dataclass(frozen=True)
class TilePair:
    """A co-located PAN tile and MS tile with their geometric relationship.

    Attributes
    ----------
    pan : Raster
        Single-band high-resolution reference (native or synthetic PAN).
    ms : Raster
        Low-resolution multispectral bands.
    ratio : int
        PAN pixels per MS pixel along each axis.
    ms_window, pan_window : tuple of int
        ``(row_off, col_off, height, width)`` in the source scenes.
    ms_center_offset_pan_px : tuple of float
        Grid offset, see the module docstring.
    sensor : str
        Sensor key in ``configs/sensors.yaml``.
    hr_bands : Raster or None
        High-resolution bands a synthetic PAN was computed from (``None`` for a native PAN).

    Digital numbers are kept as stored; ``attrs["radiometry"]`` on each raster holds the
    ``(gain, offset)`` per band for conversion to reflectance.
    """

    pan: Raster
    ms: Raster
    ratio: int
    ms_window: PixelWindow
    pan_window: PixelWindow
    ms_center_offset_pan_px: tuple[float, float]
    sensor: str
    hr_bands: Raster | None = None

    @property
    def nodata_fraction(self) -> float:
        """Fraction of MS pixels where every band equals the nodata value."""
        if self.ms.nodata is None:
            return 0.0
        data = self.ms.data if self.ms.data.ndim == 3 else self.ms.data[:, :, None]
        return float(np.mean(np.all(data == self.ms.nodata, axis=2)))

    @property
    def has_synthetic_pan(self) -> bool:
        """True when the PAN was synthesized from high-resolution bands."""
        return self.hr_bands is not None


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
    return (math.floor(pan_row + 0.5), math.floor(pan_col + 0.5), height * ratio, width * ratio)


def ms_center_offset(
    pan_transform: Affine, ms_transform: Affine, ratio: int
) -> tuple[float, float]:
    """Offset of the first MS pixel centre from the centre of its edge-aligned PAN block.

    Both transforms must be those of the tiles (window transforms), not of the full scenes.
    """
    x, y = ms_transform * (0.5, 0.5)
    col, row = ~pan_transform * (x, y)
    return (round(col - ratio / 2.0, 6), round(row - ratio / 2.0, 6))


def synthesize_pan(hr_bands: Raster, weights: list[float] | None = None) -> np.ndarray:
    """Weighted mean of high-resolution bands: ``PAN = sum_k w_k B_k / sum_k w_k``.

    Pixels where any band is nodata are set to the nodata value.
    """
    data = hr_bands.data if hr_bands.data.ndim == 3 else hr_bands.data[:, :, None]
    w = np.ones(data.shape[2]) if weights is None else np.asarray(weights, dtype=np.float64)
    pan = data @ (w / w.sum())
    if hr_bands.nodata is not None:
        pan[np.any(data == hr_bands.nodata, axis=2)] = hr_bands.nodata
    return pan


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
        Sensor definition (file patterns, band names, ratio, radiometry).
    ms_window : tuple of int
        ``(row_off, col_off, height, width)`` on the MS grid.

    Returns
    -------
    TilePair
        PAN and MS tiles (``float64`` digital numbers) with their alignment and radiometry.
    """
    product_dir = Path(product_dir)
    ms_paths = [find_band_file(product_dir, f) for f in sensor.ms]
    hr_paths = [find_band_file(product_dir, f) for f in sensor.high_res_files]
    ms_infos = [describe_raster(p) for p in ms_paths]
    hr_infos = [describe_raster(p) for p in hr_paths]
    _check_same_grid(ms_infos, "MS")
    _check_same_grid(hr_infos, "high-resolution")
    _check_ratio(hr_infos[0], ms_infos[0], sensor.ratio)

    radiometry = resolve_radiometry(product_dir, sensor)
    pan_window = pan_window_for(
        ms_window, ms_infos[0].transform, hr_infos[0].transform, sensor.ratio
    )
    provenance = {"sensor": sensor_name}

    ms = _read_stack(ms_paths, sensor.ms, ms_window, sensor.nodata, radiometry, provenance)
    hr = _read_stack(
        hr_paths, sensor.high_res_files, pan_window, sensor.nodata, radiometry, provenance
    )
    if sensor.has_native_pan:
        pan, hr_bands = hr, None
    else:
        hr_bands = hr
        pan_coeffs = _synthetic_pan_radiometry(
            hr.band_names, radiometry, sensor.pan_synthesis.weights
        )
        pan = Raster(
            synthesize_pan(hr, sensor.pan_synthesis.weights),
            ("pan",),
            nodata=sensor.nodata,
            transform=hr.transform,
            crs=hr.crs,
            source_dtype=hr.source_dtype,
            attrs={**hr.attrs, "radiometry": {"pan": pan_coeffs}, "synthetic_from": hr.band_names},
        )

    return TilePair(
        pan=pan,
        ms=ms,
        ratio=sensor.ratio,
        ms_window=tuple(int(v) for v in ms_window),
        pan_window=pan_window,
        ms_center_offset_pan_px=ms_center_offset(pan.transform, ms.transform, sensor.ratio),
        sensor=sensor_name,
        hr_bands=hr_bands,
    )


def save_tile_pair(pair: TilePair, out_dir: str | Path, name: str) -> dict[str, Path]:
    """Write ``<name>_pan.tif``, ``<name>_ms.tif``, optional ``<name>_hr.tif`` and ``<name>.json``.

    A synthetic PAN is stored as ``float32`` (a weighted mean is not an integer).
    """
    out_dir = Path(out_dir)
    pan_dtype = "float32" if pair.has_synthetic_pan else None
    paths = {
        "pan": write_geotiff(out_dir / f"{name}_pan.tif", pair.pan, dtype=pan_dtype),
        "ms": write_geotiff(out_dir / f"{name}_ms.tif", pair.ms),
        "meta": out_dir / f"{name}.json",
    }
    if pair.hr_bands is not None:
        paths["hr"] = write_geotiff(out_dir / f"{name}_hr.tif", pair.hr_bands)

    meta: dict[str, Any] = {
        "name": name,
        "sensor": pair.sensor,
        "ratio": pair.ratio,
        "ms_window": list(pair.ms_window),
        "pan_window": list(pair.pan_window),
        "ms_band_names": list(pair.ms.band_names),
        "hr_band_names": list(pair.hr_bands.band_names) if pair.hr_bands else None,
        "pan_source": "synthetic" if pair.has_synthetic_pan else "native",
        "ms_center_offset_pan_px": list(pair.ms_center_offset_pan_px),
        "nodata": pair.ms.nodata,
        "nodata_fraction": pair.nodata_fraction,
        "crs": pair.ms.crs,
        "radiometry": {
            **pair.ms.attrs.get("radiometry", {}),
            **pair.pan.attrs.get("radiometry", {}),
            **(pair.hr_bands.attrs.get("radiometry", {}) if pair.hr_bands else {}),
        },
        "sources": {"pan": pair.pan.attrs.get("sources"), "ms": pair.ms.attrs.get("sources")},
    }
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return paths


def load_tile_pair(out_dir: str | Path, name: str) -> TilePair:
    """Load a tile pair written by :func:`save_tile_pair`."""
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
    coefficients = {k: tuple(v) for k, v in meta.get("radiometry", {}).items()}

    def load(suffix: str, names: list[str]) -> Raster:
        raster = read_raster(out_dir / f"{name}_{suffix}.tif", band_names=names)
        attrs = {
            "sensor": meta["sensor"],
            "tile": name,
            "radiometry": {b: coefficients[b] for b in names if b in coefficients},
        }
        return replace(raster, nodata=meta.get("nodata", raster.nodata), attrs=attrs)

    hr_names = meta.get("hr_band_names")
    return TilePair(
        pan=load("pan", ["pan"]),
        ms=load("ms", meta["ms_band_names"]),
        ratio=int(meta["ratio"]),
        ms_window=tuple(meta["ms_window"]),
        pan_window=tuple(meta["pan_window"]),
        ms_center_offset_pan_px=tuple(meta["ms_center_offset_pan_px"]),
        sensor=meta["sensor"],
        hr_bands=load("hr", hr_names) if hr_names else None,
    )


def _read_stack(
    paths: list[Path],
    band_files: list[BandFile],
    window: PixelWindow,
    nodata: float | None,
    radiometry: dict[str, BandRadiometry],
    provenance: dict[str, Any],
) -> Raster:
    """Read one window from several files on the same grid and stack their bands."""
    parts = [
        read_raster(path, window=window, band_names=band_file.bands)
        for path, band_file in zip(paths, band_files, strict=True)
    ]
    data = np.concatenate(
        [p.data if p.data.ndim == 3 else p.data[:, :, None] for p in parts], axis=2
    )
    names = tuple(band for band_file in band_files for band in band_file.bands)
    return Raster(
        data=data if data.shape[2] > 1 else data[:, :, 0],
        band_names=names,
        nodata=nodata,
        transform=parts[0].transform,
        crs=parts[0].crs,
        source_dtype=parts[0].source_dtype,
        attrs={
            **provenance,
            "sources": [str(p) for p in paths],
            "radiometry": {b: (radiometry[b].gain, radiometry[b].offset) for b in names},
        },
    )


def _synthetic_pan_radiometry(
    names: tuple[str, ...], radiometry: dict[str, BandRadiometry], weights: list[float] | None
) -> tuple[float, float]:
    """Coefficients of a weighted-mean PAN; exact when the bands share one gain."""
    w = np.ones(len(names)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    gains = np.array([radiometry[b].gain for b in names])
    offsets = np.array([radiometry[b].offset for b in names])
    if not np.allclose(gains, gains[0]):
        raise ValueError(
            f"Synthetic PAN bands {names} have different gains {gains.tolist()}; a weighted "
            "mean of their digital numbers has no single reflectance conversion."
        )
    return (float(gains[0]), float(w @ offsets))


def _check_size(size: int, height: int, width: int) -> None:
    if size <= 0 or size > height or size > width:
        raise ValueError(f"Window size {size} does not fit in an MS scene of {height} x {width}.")


def _check_same_grid(infos: list[RasterInfo], label: str) -> None:
    first = infos[0]
    for info in infos[1:]:
        if info.transform != first.transform or (info.height, info.width) != (
            first.height,
            first.width,
        ):
            raise ValueError(
                f"{label} files {first.path.name} and {info.path.name} are not on one grid."
            )
        if info.crs != first.crs:
            raise ValueError(f"{label} files {first.path.name} and {info.path.name} differ in CRS.")


def _check_ratio(pan_info: RasterInfo, ms_info: RasterInfo, ratio: int) -> None:
    if pan_info.crs != ms_info.crs:
        raise ValueError(f"PAN CRS {pan_info.crs} differs from MS CRS {ms_info.crs}.")
    measured = ms_info.resolution[0] / pan_info.resolution[0]
    if not math.isclose(measured, ratio, rel_tol=1e-6):
        raise ValueError(
            f"MS/PAN resolution ratio is {measured:g}, sensor definition says {ratio}."
        )
