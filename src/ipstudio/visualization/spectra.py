"""Displaying spectra, transfer functions and filtering results.

All spectrum images are centred (DC in the middle) for display only; computation always uses
the unshifted layout. Array helpers return ``[0, 1]`` images for the app; the ``*_figure``
functions return Matplotlib figures for notebooks and saved reports.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ipstudio.frequency.fft_engine import center, log_magnitude, phase
from ipstudio.frequency.frequency_filters import MAX_RADIAL_FREQUENCY
from ipstudio.visualization.display import percentile_stretch

__all__ = [
    "SPECTRUM_PANEL_SIZE",
    "filtering_figure",
    "phase_image",
    "radial_profile",
    "response_figure",
    "spectrum_image",
    "spectrum_panel",
    "spectrum_panel_figure",
    "square_frequency_grid",
    "transfer_image",
    "transfer_panel",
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


#: Side of the square spectrum panels shown in the app.
SPECTRUM_PANEL_SIZE = 512


def square_frequency_grid(centered: np.ndarray, size: int = SPECTRUM_PANEL_SIZE) -> np.ndarray:
    """Resample a centred spectrum onto a ``size x size`` grid with equal frequency scales.

    A spectrum always spans -0.5 to 0.5 cycles per pixel along both axes; only the number of
    samples follows the image shape. Drawn at its native ``M x N`` shape, a non-square
    spectrum uses different scales for the two frequency axes and a circular filter looks
    elliptical. Resampling to a square restores one common scale (display only).
    """
    values = np.ascontiguousarray(centered, dtype=np.float32)
    height, width = values.shape
    shrinking = height >= size and width >= size
    method = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(values, (size, size), interpolation=method).astype(np.float64)


def spectrum_panel(amplitude: np.ndarray, size: int = SPECTRUM_PANEL_SIZE) -> np.ndarray:
    """Square, centred ``log(1 + |F|)`` panel in ``[0, 1]`` from an unshifted amplitude."""
    shown = square_frequency_grid(center(np.log1p(np.abs(amplitude))), size)
    low, high = float(shown.min()), float(shown.max())
    return (shown - low) / (high - low) if high > low else np.zeros_like(shown)


def transfer_panel(
    transfer: Callable[..., np.ndarray], size: int = SPECTRUM_PANEL_SIZE
) -> np.ndarray:
    """Transfer function evaluated directly on a square grid, centred, scaled to its maximum.

    Filters are defined in cycles per pixel, so they can be drawn on any grid; a square one
    shows a circular filter as a circle.
    """
    return transfer_image(transfer((size, size)))


def spectrum_panel_figure(panel: np.ndarray, title: str, *, cmap: str = "magma") -> Figure:
    """Draw a square spectrum panel with both axes in cycles per pixel."""
    fig, ax = plt.subplots(figsize=(4.2, 4.2), layout="constrained")
    ax.imshow(panel, cmap=cmap, extent=(-0.5, 0.5, 0.5, -0.5), vmin=0.0, vmax=1.0)
    ticks = [-0.5, -0.25, 0.0, 0.25, 0.5]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("horizontal frequency (cycles/pixel)", fontsize=8)
    ax.set_ylabel("vertical frequency (cycles/pixel)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)
    return fig
