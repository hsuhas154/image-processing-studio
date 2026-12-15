"""Pictures of a pipeline run, shared by the saved report and the app's Pipeline page.

Panels are ``(title, image in [0, 1])`` pairs: the report draws them into figures, the app shows
them as they are. Every colour picture of a run uses the interpolated image's range, so the
sharpened and the interpolated bands can be compared by eye.
"""

from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ipstudio.frequency.fft_engine import analysis_amplitude
from ipstudio.pipeline.damage import DamageTest
from ipstudio.pipeline.runner import PipelineRun
from ipstudio.visualization.display import linear_stretch, percentile_limits

__all__ = [
    "ZOOM",
    "busiest",
    "checks_figure",
    "colour",
    "damage_panels",
    "grey",
    "overview_panels",
    "panel_figure",
    "vegetation",
    "zoom_panels",
]

#: Side, in PAN pixels, of the zoomed crops.
ZOOM = 192

Panel = tuple[str, np.ndarray]


def colour(run: PipelineRun, image: np.ndarray) -> np.ndarray:
    """Three of the MS bands as a picture, all on the interpolated image's range.

    Natural colours where the MS image has them; Sentinel-2's 20 m bands get an infrared view.
    """
    names = list(run.tile.ms.band_names)
    wanted = run.sensor.true_color
    if not set(wanted) <= set(names):
        wanted = ("swir1", "nir_narrow", "red_edge1")
    index = [names.index(b) for b in wanted]
    limits = percentile_limits(run.results.get("interpolated")[:, :, index], per_band=True)
    return linear_stretch(image[:, :, index], *limits)


def grey(image: np.ndarray) -> np.ndarray:
    """One band stretched between its 2nd and 98th percentiles."""
    return linear_stretch(image, *percentile_limits(image))


def vegetation(index: np.ndarray) -> np.ndarray:
    """NDVI from red (-1) through yellow (0) to green (+1)."""
    return matplotlib.colormaps["RdYlGn"](np.clip(index / 2 + 0.5, 0, 1))[:, :, :3]


def busiest(pan: np.ndarray, side: int) -> tuple[slice, slice]:
    """Crop with the most contrast, so that a zoom shows something worth seeing."""
    best, where = -1.0, (0, 0)
    for row in range(0, pan.shape[0] - side + 1, side):
        for col in range(0, pan.shape[1] - side + 1, side):
            spread = float(pan[row : row + side, col : col + side].std())
            if spread > best:
                best, where = spread, (row, col)
    return tuple(slice(w, w + side) for w in where)


def overview_panels(run: PipelineRun, cut: tuple[slice, slice] | None = None) -> list[Panel]:
    """PAN, interpolated and sharpened bands, the picture and NDVI, whole or cut out."""
    get = run.results.get
    cut = cut or (slice(None), slice(None))
    return [
        ("PAN", grey(get("pan"))[cut]),
        ("MS, interpolated", colour(run, get("interpolated"))[cut]),
        ("Sharpened", colour(run, get("sharpened"))[cut]),
        ("Picture (display only)", get("picture")[cut]),
        ("NDVI, red -1 to green +1", vegetation(get("ndvi"))[cut]),
    ]


def zoom_panels(run: PipelineRun, side: int = ZOOM) -> list[Panel]:
    """:func:`overview_panels` of the crop with the most contrast."""
    pan = run.results.get("pan")
    return overview_panels(run, busiest(pan, min(side, *pan.shape)))


def damage_panels(test: DamageTest, side: int = ZOOM) -> list[Panel]:
    """Show the clean, damaged and repaired results, and the two errors on one scale."""
    clean, ignored, repaired = (
        r.results.get("sharpened") for r in (test.clean, test.ignored, test.repaired)
    )
    cut = busiest(test.clean.results.get("pan"), min(side, *clean.shape[:2]))
    errors = [x.mean(axis=2) - clean.mean(axis=2) for x in (ignored, repaired)]
    scale = float(np.percentile(np.abs(errors[0]), 99)) or 1.0
    return [
        ("Clean region, sharpened", colour(test.clean, clean)[cut]),
        ("Damaged, not corrected", colour(test.clean, ignored)[cut]),
        ("Damaged, corrected", colour(test.clean, repaired)[cut]),
        (f"Error, not corrected (±{scale:.4f})", np.clip(0.5 + errors[0] / scale / 2, 0, 1)[cut]),
        ("Error, corrected (same scale)", np.clip(0.5 + errors[1] / scale / 2, 0, 1)[cut]),
    ]


def _figure(panels: int, width: float, height: float) -> tuple[Figure, list]:
    fig = Figure(figsize=(width * panels, height), layout="constrained")
    FigureCanvasAgg(fig)  # drawn without a window, whatever the caller's setup
    return fig, list(np.atleast_1d(fig.subplots(1, panels)))


def panel_figure(panels: list[Panel], width: float = 3.4, height: float = 3.75) -> Figure:
    """Panels side by side, each with its title."""
    fig, axes = _figure(len(panels), width, height)
    for ax, (title, image) in zip(axes, panels, strict=True):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)  # averages when it has to shrink
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    return fig


def checks_figure(run: PipelineRun) -> Figure:
    """Spectrum of the PAN with the patterns found, and the position of every band."""
    fig, (left, right) = _figure(2, width=5.2, height=4.4)
    amplitude = np.fft.fftshift(analysis_amplitude(run.results.get("pan_as_delivered"))[0])
    left.imshow(grey(np.log1p(amplitude)), cmap="gray", extent=(-0.5, 0.5, 0.5, -0.5))
    peaks = run.results.get("peaks")
    for peak in peaks:
        for sign in (1, -1):
            left.plot(
                sign * peak.fv, sign * peak.fu, "o", ms=13, mfc="none", mec="#f47230", mew=1.6
            )
    left.set_title(f"Spectrum of the PAN (periodic patterns: {len(peaks)})", fontsize=10)
    left.set_xlabel("cycles per pixel, right")
    left.set_ylabel("cycles per pixel, down")

    threshold = run.config.corrections.shift_px
    names = run.tile.ms.band_names
    for row, shift in enumerate(run.results.get("alignment").bands):
        if shift is not None:
            tint = "#f47230" if shift.matters(threshold) else "#00891a"
            right.errorbar(shift.size, row, xerr=shift.error, fmt="o", color=tint, ms=7, capsize=3)
    right.axvline(threshold, color="black", lw=1, ls="--")
    right.set_yticks(range(len(names)), names)
    right.set_ylim(len(names) - 0.4, -0.6)
    right.set_xlim(left=-0.02, right=max(right.get_xlim()[1], 1.5 * threshold))
    right.set_xlabel("shift, MS pixels (dashed: correct above this)")
    right.set_title("Position of every band", fontsize=10)
    right.spines[["top", "right"]].set_visible(False)
    return fig
