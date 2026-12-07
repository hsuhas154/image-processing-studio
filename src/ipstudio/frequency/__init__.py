"""Fourier-domain analysis, filtering, high-boost enhancement and phase correlation."""

from ipstudio.frequency.frequency_filters import FilterSpec, apply_transfer, filter_operation
from ipstudio.frequency.highboost import EmphasisFilter, enhance, highboost
from ipstudio.frequency.interference import InterferenceRemoval, remove_interference
from ipstudio.frequency.notch import NotchFilter, detect_periodic_peaks
from ipstudio.frequency.phase_correlation import fourier_shift, phase_correlation

__all__ = [
    "EmphasisFilter",
    "FilterSpec",
    "InterferenceRemoval",
    "NotchFilter",
    "apply_transfer",
    "detect_periodic_peaks",
    "enhance",
    "filter_operation",
    "fourier_shift",
    "highboost",
    "phase_correlation",
    "remove_interference",
]
