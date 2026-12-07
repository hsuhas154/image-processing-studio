"""Fourier-domain analysis, filtering and high-boost enhancement."""

from ipstudio.frequency.frequency_filters import FilterSpec, apply_transfer, filter_operation
from ipstudio.frequency.highboost import EmphasisFilter, enhance, highboost

__all__ = [
    "EmphasisFilter",
    "FilterSpec",
    "apply_transfer",
    "enhance",
    "filter_operation",
    "highboost",
]
