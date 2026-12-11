r"""Orthorectification of sensor-geometry images from their rational polynomial coefficients.

A sensor-geometry product (Pleiades Neo "SEN", for example) has no map grid: rational
polynomial coefficients (RPCs) give, for a ground point (longitude, latitude, height above the
WGS 84 ellipsoid), its image position (row, column). To carry the image onto a map grid, every
target pixel centre is converted to longitude and latitude, assigned a terrain height, and
projected into the image by the RPCs; the image is sampled there.

Without a terrain model the height is a constant. An error in it moves the result along the
viewing direction by ``tan(incidence)`` metres per metre of height: about 0.75 at the 37 degree
incidence of the La Crau Pleiades Neo product. :meth:`RpcOrtho.parallax` gives that vector.
Heights are ellipsoidal: around La Crau the geoid is about 50 m above the ellipsoid, so ground
at sea level is at about 50 m.

The image is read at a reduced resolution (``decimation``; JPEG 2000 files hold these levels)
and smoothed by a Gaussian of half the target-to-source pixel ratio before bilinear sampling.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import RPCTransformer
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy.ndimage import map_coordinates

from ipstudio.restoration.reference_mtf import Grid
from ipstudio.spatial.filters import gaussian_blur

__all__ = ["RpcOrtho"]


class RpcOrtho:
    """Orthorectify windows of a sensor-geometry image (RPCs) onto grids of the map ``crs``."""

    def __init__(self, path: str | Path, crs: str, decimation: int = 2) -> None:
        self.path = Path(path)
        self.crs = crs
        self.decimation = decimation
        with rasterio.open(path) as src:
            self.rpcs = src.rpcs
            self.shape = (src.height, src.width)

    def image_coordinates(
        self, grid: Grid, shape: tuple[int, int], height: float, step: int = 32
    ) -> tuple[np.ndarray, np.ndarray]:
        """Image ``(row, col)`` (GDAL corner convention) of every target pixel centre.

        The RPC mapping is smooth, so it is evaluated every ``step`` pixels and interpolated.
        """
        rows = np.unique(np.r_[np.arange(0, shape[0], step), shape[0] - 1]).astype(float)
        cols = np.unique(np.r_[np.arange(0, shape[1], step), shape[1] - 1]).astype(float)
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        x, y = grid.centres(rr.ravel(), cc.ravel())
        lon, lat = warp_transform(self.crs, "EPSG:4326", x, y)
        transformer = RPCTransformer(self.rpcs)
        r, c = transformer.rowcol(lon, lat, zs=np.full(len(lon), height), op=lambda v: v)
        r = np.asarray(r).reshape(rr.shape)
        c = np.asarray(c).reshape(rr.shape)
        tr, tc = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
        at = [np.interp(tr[:, 0], rows, np.arange(len(rows))), None]
        at[1] = np.interp(tc[0], cols, np.arange(len(cols)))
        coords = np.meshgrid(at[0], at[1], indexing="ij")
        return (
            map_coordinates(r, coords, order=1),
            map_coordinates(c, coords, order=1),
        )

    def render(
        self, grid: Grid, shape: tuple[int, int], heights: list[float], nodata_share: float = 0.02
    ) -> list[np.ndarray]:
        """Render the image on ``grid`` at each constant terrain height (one read for all)."""
        coordinates = [self.image_coordinates(grid, shape, h) for h in heights]
        d = self.decimation
        low = min(r.min() for r, _ in coordinates) - 16
        high = max(r.max() for r, _ in coordinates) + 16
        left = min(c.min() for _, c in coordinates) - 16
        right = max(c.max() for _, c in coordinates) + 16
        row0, col0 = int(low) // d * d, int(left) // d * d
        rows = (int(np.ceil(high)) - row0) // d * d + d
        cols = (int(np.ceil(right)) - col0) // d * d + d
        if row0 < 0 or col0 < 0 or row0 + rows > self.shape[0] or col0 + cols > self.shape[1]:
            raise ValueError("window outside the image")
        with rasterio.open(self.path) as src:
            data = src.read(
                1,
                window=Window(col0, row0, cols, rows),
                out_shape=(rows // d, cols // d),
                resampling=Resampling.average,
            ).astype(np.float64)
        if (data == 0).mean() > nodata_share:
            raise ValueError("window has nodata")
        pixel_m = grid.pixel / np.median(np.abs(np.diff(coordinates[0][1][0]))) * d
        data = gaussian_blur(data, max(0.5 * grid.pixel / pixel_m, 0.3))
        # Reduced pixel j covers full-resolution corner coordinates [start + j d, start + (j+1) d).
        return [
            map_coordinates(
                data, [(r - row0) / d - 0.5, (c - col0) / d - 0.5], order=1, mode="nearest"
            )
            for r, c in coordinates
        ]

    def parallax(self, x: float, y: float, height: float, delta: float = 50.0) -> np.ndarray:
        """Displacement (east, north metres) of content per metre of height underestimated.

        Ground at true height ``height + delta`` is seen at image position ``P``; the ortho at
        ``height`` places ``P`` where the RPC at ``height`` maps it.
        """
        transformer = RPCTransformer(self.rpcs)
        (lon,), (lat,) = warp_transform(self.crs, "EPSG:4326", [x], [y])
        (r,), (c,) = transformer.rowcol([lon], [lat], zs=[height + delta], op=lambda v: v)
        (lon2,), (lat2,) = transformer.xy([r], [c], zs=[height], offset="ul")
        (x2,), (y2,) = warp_transform("EPSG:4326", self.crs, [lon2], [lat2])
        return np.array([x2 - x, y2 - y]) / delta
