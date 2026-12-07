"""Displaying spectra, transfer functions and filtering results.

All spectrum images are centred (DC in the middle) for display only; computation always uses
the unshifted layout. Array helpers return ``[0, 1]`` images for the app; the ``*_figure``
functions return Matplotlib figures for notebooks and saved reports.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ipstudio.frequency.fft_engine import center, log_magnitude, phase
from ipstudio.frequency.frequency_filters import MAX_RADIAL_FREQUENCY
from ipstudio.visualization.display import percentile_stretch

__all__ = [
    "filtering_figure",
    "phase_image",
    "radial_profile",
    "response_figure",
    "spectrum_image",
    "transfer_image",
]


def spectrum_image(spectrum: np.ndarray) -> np.ndarray:
    """Centred ``log(1 + |F|)`` scaled to ``[0, 1]`` by its range."""
    log_mag = center(log_magnitude(spectrum))
    low, high = float(log_mag.min()), float(log_mag.max())
    return (log_mag - low) / (high - low) if high > low else np.zeros_like(log_mag)


def phase_image(spectrum: np.ndarray) -> np.ndarray:
    """Centred phase mapped from ``(-pi, pi]`` to ``[0, 1]``."""
    return (center(phase(spectrum)) + np.pi) / (2.0 * np.pi)


def transfer_image(transfer: np.ndarray, vmax: float | None = None) -> np.ndarray:
    """Centred transfer function divided by ``vmax`` (default: its maximum, at least 1)."""
    h = center(np.asarray(transfer, dtype=np.float64))
    scale = vmax if vmax is not None else max(1.0, float(h.max()))
    return np.clip(h / scale, 0.0, 1.0)


def radial_profile(
    response: Callable[[np.ndarray], np.ndarray], samples: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a radial response ``H(D)`` from DC to the grid corner.

    Returns
    -------
    frequencies, values : np.ndarray
        Distance from DC in cycles per pixel and the corresponding gain.
    """
    d = np.linspace(0.0, MAX_RADIAL_FREQUENCY, samples)
    return d, np.asarray(response(d), dtype=np.float64)


def response_figure(
    responses: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    *,
    title: str = "Radial frequency response",
) -> Figure:
    """Plot several radial responses ``H(D)`` on one axis (cutoff behaviour at a glance)."""
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for label, response in responses.items():
        ax.plot(*radial_profile(response), label=label)
    ax.axvline(0.5, color="0.6", linestyle=":", linewidth=1)
    ax.text(0.5, ax.get_ylim()[1], " Nyquist (axes)", va="top", fontsize=8, color="0.4")
    ax.set_xlabel("Distance from DC, D (cycles per pixel)")
    ax.set_ylabel("Gain H(D)")
    ax.set_xlim(0, MAX_RADIAL_FREQUENCY)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    return fig


def filtering_figure(
    original: np.ndarray,
    spectrum: np.ndarray,
    transfer: np.ndarray,
    result: np.ndarray,
    *,
    title: str | None = None,
) -> Figure:
    """Four panels: original image, centred log spectrum, transfer function, filtered image.

    Images are percentile-stretched for display; the transfer function is shown on its true
    scale (gains above 1 are visible for emphasis filters).
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), layout="constrained")
    panels = [
        ("Original", percentile_stretch(original), "gray"),
        ("Log magnitude spectrum (centred)", spectrum_image(spectrum), "magma"),
        ("Transfer function H(u, v)", center(transfer), "viridis"),
        ("Filtered", percentile_stretch(result), "gray"),
    ]
    for ax, (label, image, cmap) in zip(axes, panels, strict=True):
        shown = ax.imshow(image, cmap=cmap)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
        if label.startswith("Transfer"):
            fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.02)
    if title:
        fig.suptitle(title)
    return fig
