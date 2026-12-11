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
    "ZOOM_EXTENTS",
    "filtering_figure",
    "gain_panel",
    "phase_image",
    "radial_profile",
    "response_figure",
    "spectrum_image",
    "spectrum_panel",
    "spectrum_panel_figure",
    "square_frequency_grid",
    "transfer_image",
    "zoom_extent",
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
    # The Nyquist label sits just above the plotting frame and the legend below the axes, so
    # neither can touch a curve (checked by visualization.plots.label_collisions in the tests).
    ax.annotate(
        "Nyquist (axes)",
        xy=(0.5, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
        color="0.4",
    )
    ax.set_xlabel("Distance from DC, D (cycles per pixel)")
    ax.set_ylabel("Gain H(D)")
    ax.set_xlim(0, MAX_RADIAL_FREQUENCY)
    ax.set_title(title, pad=14)
    ax.grid(alpha=0.3)
    fig.legend(loc="outside lower center", ncol=min(4, len(responses)), frameon=False, fontsize=8)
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


def gain_panel(
    transfer: Callable[..., np.ndarray],
    response: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    extent: float = 0.5,
    size: int = SPECTRUM_PANEL_SIZE,
    evaluate: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Return true gains ``|H|``, centred, on a square grid spanning ``±extent`` cycles/pixel.

    The values are not rescaled, so a colour scale can show the actual gain. Filters that can
    be evaluated at arbitrary frequencies (a radial ``response(d)``, or ``evaluate(fu, fv)``
    for any filter, such as notches) are computed directly at the displayed frequencies, which
    allows zooming in on small structures near DC; other filters are drawn over the full range
    from their FFT-grid transfer function.
    """
    f = (np.arange(size) - size // 2) * (2.0 * extent / size)  # DC at size // 2
    if response is not None:
        return np.abs(np.asarray(response(np.hypot(f[:, None], f[None, :])), dtype=np.float64))
    if evaluate is not None:
        return np.abs(np.asarray(evaluate(f[:, None], f[None, :]), dtype=np.float64))
    if extent != 0.5:
        raise ValueError("Only filters that can be evaluated at any frequency can be zoomed.")
    return np.abs(center(np.asarray(transfer((size, size)))))


ZOOM_EXTENTS = (0.05, 0.1, 0.25, 0.5)


def zoom_extent(radius: float | None, *, margin: float = 2.5) -> float:
    """Smallest half-width in ``ZOOM_EXTENTS`` showing ``margin x radius`` (cycles per pixel).

    A cutoff of 0.025 drawn over the full -0.5 to 0.5 range is a dot of a few screen pixels;
    zooming to ±0.1 makes its shape readable. ``None`` (no characteristic radius) keeps the
    full range.
    """
    if radius is None:
        return 0.5
    return next((z for z in ZOOM_EXTENTS if z >= margin * radius), 0.5)


def spectrum_panel_figure(
    panel: np.ndarray,
    title: str,
    *,
    cmap: str = "magma",
    extent: float = 0.5,
    vmax: float = 1.0,
    colorbar: str | None = None,
) -> Figure:
    """Draw a square spectrum panel with both axes in cycles per pixel.

    Parameters
    ----------
    panel : np.ndarray
        Square, centred values.
    title : str
        Panel title.
    cmap : str
        Matplotlib colour map.
    extent : float
        Half-width of the frequency range shown (0.5: the whole spectrum).
    vmax : float
        Value mapped to the top of the colour map (the bottom is 0).
    colorbar : str, optional
        Label of a colour bar; ``None`` draws none.
    """
    fig, ax = plt.subplots(figsize=(4.2, 4.2), layout="constrained")
    image = ax.imshow(
        panel, cmap=cmap, extent=(-extent, extent, extent, -extent), vmin=0.0, vmax=vmax
    )
    ticks = [-extent, -extent / 2, 0.0, extent / 2, extent]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("horizontal frequency (cycles/pixel)", fontsize=8)
    ax.set_ylabel("vertical frequency (cycles/pixel)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)
    if colorbar is not None:
        bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
        bar.set_label(colorbar, fontsize=8)
        bar.ax.tick_params(labelsize=7)
    return fig
