"""Spatial-domain processing: histograms, point operations, convolution and filters."""

from ipstudio.spatial.clahe import build_clahe, clahe
from ipstudio.spatial.convolution import convolve, correlate
from ipstudio.spatial.filters import SpatialFilter
from ipstudio.spatial.histogram import (
    IntensityMap,
    build_equalization,
    equalize,
    match_histograms,
)

__all__ = [
    "IntensityMap",
    "SpatialFilter",
    "build_clahe",
    "build_equalization",
    "clahe",
    "convolve",
    "correlate",
    "equalize",
    "match_histograms",
]
