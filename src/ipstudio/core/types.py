"""Core data types.

``Raster`` carries pixel data together with the metadata needed to keep satellite products
physically meaningful: band names, nodata value, georeferencing and native bit depth. Algorithms
operate on plain ``numpy`` arrays; ``Raster`` is the container that travels through I/O and the
pipeline so that results can be written back as valid, georeferenced files.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ipstudio.core.validation import ensure_image

if TYPE_CHECKING:
    from affine import Affine

__all__ = ["Raster"]


@dataclass(frozen=True)
class Raster:
    """Image data with band names and optional georeferencing.

    Parameters
    ----------
    data : np.ndarray
        Pixel values, ``(H, W)`` for a single band or ``(H, W, B)`` channel-last.
    band_names : tuple of str
        One name per band (for example ``("red", "green", "blue", "nir")``).
    nodata : float or None
        Value marking invalid pixels, if any.
    transform : affine.Affine or None
        Pixel-to-map affine transform (rasterio convention: maps the upper-left corner of a
        pixel to map coordinates).
    crs : str or None
        Coordinate reference system as WKT or ``"EPSG:xxxx"``. ``None`` for sensor-geometry
        products.
    source_dtype : str
        Data type the values were stored with on disk (for example ``"uint16"``).
    attrs : dict
        Free-form provenance metadata (sensor, acquisition date, product level, ...).
    """

    data: np.ndarray
    band_names: tuple[str, ...]
    nodata: float | None = None
    transform: Affine | None = None
    crs: str | None = None
    source_dtype: str = "float64"
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ensure_image(self.data, "Raster.data")
        object.__setattr__(self, "band_names", tuple(str(b) for b in self.band_names))
        if len(self.band_names) != self.n_bands:
            raise ValueError(
                f"Raster has {self.n_bands} band(s) but {len(self.band_names)} band name(s): "
                f"{self.band_names}."
            )
        if len(set(self.band_names)) != len(self.band_names):
            raise ValueError(f"Band names must be unique; got {self.band_names}.")

    @property
    def height(self) -> int:
        """Number of rows."""
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        """Number of columns."""
        return int(self.data.shape[1])

    @property
    def n_bands(self) -> int:
        """Number of bands (1 for a 2-D array)."""
        return 1 if self.data.ndim == 2 else int(self.data.shape[2])

    @property
    def resolution(self) -> tuple[float, float] | None:
        """Pixel size ``(x_size, y_size)`` in map units, or ``None`` without a transform."""
        if self.transform is None:
            return None
        return (abs(float(self.transform.a)), abs(float(self.transform.e)))

    def band(self, key: int | str) -> np.ndarray:
        """Return one band as a 2-D array, selected by index or by name."""
        index = self.band_names.index(key) if isinstance(key, str) else int(key)
        if not -self.n_bands <= index < self.n_bands:
            raise IndexError(f"Band index {index} out of range for {self.n_bands} band(s).")
        return self.data if self.data.ndim == 2 else self.data[:, :, index]

    def select(self, keys: list[int | str] | tuple[int | str, ...]) -> Raster:
        """Return a new ``Raster`` holding the requested bands in the requested order."""
        indices = [self.band_names.index(k) if isinstance(k, str) else int(k) for k in keys]
        if self.data.ndim == 2:
            if any(i not in (0, -1) for i in indices):
                raise IndexError("A single-band raster only has band 0.")
            data = np.repeat(self.data[:, :, None], len(indices), axis=2)
        else:
            data = self.data[:, :, indices]
        if data.ndim == 3 and data.shape[2] == 1:
            data = data[:, :, 0]
        names = tuple(self.band_names[i] for i in indices)
        return replace(self, data=data, band_names=names)

    def with_data(self, data: np.ndarray, band_names: tuple[str, ...] | None = None) -> Raster:
        """Return a copy with new pixel data and the same metadata.

        The spatial grid (transform, CRS) is kept, so ``data`` must have the same height and
        width. Use this for per-pixel operations; resampling operations must build a new
        ``Raster`` with an updated transform.
        """
        if data.shape[:2] != self.data.shape[:2]:
            raise ValueError(
                f"with_data keeps the spatial grid; expected {self.data.shape[:2]}, "
                f"got {data.shape[:2]}."
            )
        return replace(self, data=data, band_names=band_names or self.band_names)
