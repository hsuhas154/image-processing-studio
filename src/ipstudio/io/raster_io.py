"""Windowed reading and GeoTIFF writing of satellite rasters (JP2, GeoTIFF) via rasterio.

Full scenes are far larger than memory allows (the Pleiades Neo PAN scene is 46913 x 30721
pixels), so reads are always windowed. Pixel windows are given as
``(row_off, col_off, height, width)``. Every read returns a :class:`~ipstudio.core.types.Raster`
whose transform is the transform *of the window*, so tiles stay correctly georeferenced (or, for
sensor-geometry products without a CRS, correctly placed on the product's pixel grid).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile
from rasterio.windows import Window

from ipstudio.core.types import Raster

__all__ = [
    "RASTER_EXTENSIONS",
    "PixelWindow",
    "RasterInfo",
    "describe_raster",
    "geotiff_bytes",
    "open_raster",
    "read_raster",
    "read_raster_bytes",
    "write_geotiff",
]

#: File types read through GDAL rather than OpenCV (any band count, georeferencing kept).
RASTER_EXTENSIONS = (".tif", ".tiff", ".jp2")

#: ``(row_off, col_off, height, width)`` in pixels.
PixelWindow = tuple[int, int, int, int]


@dataclass(frozen=True)
class RasterInfo:
    """Header information of a raster file (no pixel data is read)."""

    path: Path
    width: int
    height: int
    count: int
    dtype: str
    crs: str | None
    transform: Affine
    nodata: float | None
    descriptions: tuple[str | None, ...]

    @property
    def resolution(self) -> tuple[float, float]:
        """Pixel size ``(x_size, y_size)`` in map (or product pixel-grid) units."""
        return (abs(self.transform.a), abs(self.transform.e))


def describe_raster(path: str | Path) -> RasterInfo:
    """Read the header of a raster file."""
    path = Path(path)
    with open_raster(path) as src:
        return RasterInfo(
            path=path,
            width=src.width,
            height=src.height,
            count=src.count,
            dtype=src.dtypes[0],
            crs=src.crs.to_string() if src.crs else None,
            transform=src.transform,
            nodata=src.nodata,
            descriptions=tuple(src.descriptions),
        )


def read_raster(
    path: str | Path,
    *,
    window: PixelWindow | None = None,
    bands: list[int] | None = None,
    band_names: list[str] | tuple[str, ...] | None = None,
    attrs: dict[str, Any] | None = None,
) -> Raster:
    """Read (a window of) a raster as ``float64`` channel-last data.

    Parameters
    ----------
    path : str or Path
        Raster file readable by GDAL (GeoTIFF, JP2 with the JP2OpenJPEG driver, ...).
    window : tuple of int, optional
        ``(row_off, col_off, height, width)``. The full raster when omitted.
    bands : list of int, optional
        1-based band indices to read (GDAL convention). All bands when omitted.
    band_names : sequence of str, optional
        Names for the bands read. Defaults to the file's band descriptions, then
        ``band1, band2, ...``.
    attrs : dict, optional
        Provenance metadata stored on the returned raster.

    Returns
    -------
    Raster
        Single-band rasters are returned as ``(H, W)``.
    """
    path = Path(path)
    with open_raster(path) as src:
        indexes = list(bands) if bands is not None else list(range(1, src.count + 1))
        rio_window = None
        transform = src.transform
        if window is not None:
            rio_window = _to_rio_window(window, src.height, src.width)
            transform = src.window_transform(rio_window)
        data = src.read(indexes, window=rio_window).astype(np.float64)
        names = band_names or _default_band_names(src.descriptions, indexes)
        raster = Raster(
            data=data[0] if data.shape[0] == 1 else np.moveaxis(data, 0, -1),
            band_names=tuple(names),
            nodata=src.nodata,
            transform=transform,
            crs=src.crs.to_string() if src.crs else None,
            source_dtype=src.dtypes[indexes[0] - 1],
            attrs={"source": str(path), **(attrs or {})},
        )
    return raster


def read_raster_bytes(content: bytes, name: str = "<upload>") -> Raster:
    """Read a whole raster from in-memory file contents (for example an app upload).

    Unlike :func:`ipstudio.io.image_io.decode_image`, this keeps every band (multispectral
    GeoTIFFs often have 4 to 13) and the georeferencing.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with MemoryFile(content) as memfile, memfile.open() as src:
            indexes = list(range(1, src.count + 1))
            data = src.read().astype(np.float64)
            return Raster(
                data=data[0] if data.shape[0] == 1 else np.moveaxis(data, 0, -1),
                band_names=tuple(_default_band_names(src.descriptions, indexes)),
                nodata=src.nodata,
                transform=src.transform,
                crs=src.crs.to_string() if src.crs else None,
                source_dtype=src.dtypes[0],
                attrs={"source": name},
            )


def write_geotiff(
    path: str | Path,
    raster: Raster,
    *,
    dtype: str | None = None,
    compress: str = "deflate",
) -> Path:
    """Write a raster as a tiled, compressed GeoTIFF with band descriptions.

    Parameters
    ----------
    path : str or Path
        Destination file.
    raster : Raster
        Data and metadata to write.
    dtype : str, optional
        Storage dtype (defaults to ``raster.source_dtype``). Integer targets are rounded and
        clipped to their valid range.
    compress : str
        GDAL compression codec.

    Returns
    -------
    Path
        The written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = dtype or raster.source_dtype
    data = raster.data if raster.data.ndim == 3 else raster.data[:, :, None]
    data = np.moveaxis(_cast(data, np.dtype(dtype)), -1, 0)

    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": raster.height,
        "width": raster.width,
        "count": raster.n_bands,
        "dtype": dtype,
        "transform": raster.transform or Affine.identity(),
        "crs": raster.crs,
        "nodata": raster.nodata,
        "compress": compress,
    }
    if raster.height >= 256 and raster.width >= 256:
        profile.update(tiled=True, blockxsize=256, blockysize=256)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(data)
            for index, name in enumerate(raster.band_names, start=1):
                dst.set_band_description(index, name)
    return path


def open_raster(path: str | Path) -> Any:
    """Open a raster for reading, with the position its product states.

    A JPEG 2000 file holds its position inside, and Airbus also delivers it as a world file
    (``.J2W``). In SPOT 6 orthos the two disagree: the position inside is the corner of the
    first pixel, but the format defines it as the pixel's centre, so GDAL shifts each image by
    half of its own pixel (PAN 0.75 m, MS 3 m: 2.25 m between them). The world file, the extent
    in the DIMAP metadata and the image content all agree on the corner. The world file is
    therefore preferred; files without one are read as before.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raster not found: {path}")
    options = {}
    if path.suffix.lower() == ".jp2":
        options["GEOREF_SOURCES"] = "WORLDFILE,PAM,INTERNAL"
    with warnings.catch_warnings():
        # Sensor-geometry products (no CRS) are valid inputs here; the warning is noise.
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        return rasterio.open(path, **options)


def _to_rio_window(window: PixelWindow, height: int, width: int) -> Window:
    row_off, col_off, win_h, win_w = (int(v) for v in window)
    if win_h <= 0 or win_w <= 0:
        raise ValueError(f"Window size must be positive; got {window}.")
    if row_off < 0 or col_off < 0 or row_off + win_h > height or col_off + win_w > width:
        raise ValueError(
            f"Window {window} (row, col, height, width) exceeds raster size {height} x {width}."
        )
    return Window(col_off=col_off, row_off=row_off, width=win_w, height=win_h)


def _default_band_names(descriptions: tuple[str | None, ...], indexes: list[int]) -> list[str]:
    names = [descriptions[i - 1] or f"band{i}" for i in indexes]
    return names if len(set(names)) == len(names) else [f"band{i}" for i in indexes]


def _cast(data: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(data), info.min, info.max).astype(dtype)
    return data.astype(dtype)


def geotiff_bytes(raster: Raster, dtype: str = "float32") -> bytes:
    """Encode a raster as GeoTIFF in memory (for downloads), keeping georeferencing."""
    data = raster.data if raster.data.ndim == 3 else raster.data[:, :, None]
    profile = {
        "driver": "GTiff",
        "height": raster.height,
        "width": raster.width,
        "count": raster.n_bands,
        "dtype": dtype,
        "transform": raster.transform or Affine.identity(),
        "crs": raster.crs,
        "compress": "deflate",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with MemoryFile() as memfile:
            with memfile.open(**profile) as dst:
                dst.write(np.moveaxis(_cast(data, np.dtype(dtype)), -1, 0))
                for index, name in enumerate(raster.band_names, start=1):
                    dst.set_band_description(index, name)
            return memfile.read()
