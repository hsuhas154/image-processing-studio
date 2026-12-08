"""Spatial-domain processing: histograms, equalization, matching and CLAHE."""

from ipstudio.spatial.clahe import build_clahe, clahe
from ipstudio.spatial.histogram import (
    IntensityMap,
    build_equalization,
    equalize,
    match_histograms,
)

__all__ = [
    "IntensityMap",
    "build_clahe",
    "build_equalization",
    "clahe",
    "equalize",
    "match_histograms",
]
