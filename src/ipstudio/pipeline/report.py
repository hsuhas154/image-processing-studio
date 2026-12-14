"""Saving a run: products, figures, scores and a report that can be read on its own.

A run folder holds

* ``report.md``: what every stage found and did, with the figures;
* ``products/``: ``sharpened.tif`` (reflectance of every band at the PAN's resolution),
  ``ndvi.tif`` and ``picture.png`` (display only);
* ``figures/``, ``scores.csv``, ``run.json`` (everything in machine-readable form) and
  ``config.yaml`` (repeats the run).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ipstudio.core.config import save_config
from ipstudio.core.provenance import provenance
from ipstudio.core.types import Raster
from ipstudio.frequency.fft_engine import analysis_amplitude
from ipstudio.io.image_io import write_image
from ipstudio.io.raster_io import write_geotiff
from ipstudio.pipeline.damage import DamageTest
from ipstudio.pipeline.runner import PipelineRun
from ipstudio.pipeline.stages import all_bands
from ipstudio.visualization.display import linear_stretch, percentile_limits, to_uint8
from ipstudio.visualization.plots import label_collisions

__all__ = ["save_run"]

ZOOM = 192
COLOURS = {"interpolated": "#8a8a8a", "sharpened": "#00891a"}
#: Scores of the report: name, explanation, and whether a low value is good.
REDUCED = (
    ("ERGAS", "relative error of all bands", True),
    ("SAM", "spectral angle, degrees", True),
    ("Q", "local agreement", False),
    ("sCC", "agreement of fine detail", False),
    ("NDVI error", "mean error of the vegetation index", True),
)
FULL = (
    ("QNR", "relations between bands and PAN kept", False),
    ("detail", "correlation of fine detail with the PAN's", False),
    ("consistency", "ERGAS of the degraded result against the delivery", True),
)


def _figure(panels: int, width: float = 3.4, height: float = 3.75) -> tuple[Figure, list]:
    fig = Figure(figsize=(width * panels, height), layout="constrained")
    FigureCanvasAgg(fig)  # drawn without a window, whatever the caller's setup
    return fig, list(np.atleast_1d(fig.subplots(1, panels)))


def _save(fig: Figure, path: Path) -> str:
    problems = label_collisions(fig)
    if problems:
        raise RuntimeError(f"{path.name}: {problems}")
    fig.savefig(path, dpi=130)
    return path.name


def _show(axes: list, images: list[tuple[str, np.ndarray]]) -> None:
    for ax, (title, image) in zip(axes, images, strict=True):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)  # averages when it has to shrink
        ax.set_title(title, fontsize=9)
        ax.axis("off")


def _colour(run: PipelineRun, image: np.ndarray) -> np.ndarray:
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


def _grey(image: np.ndarray) -> np.ndarray:
    return linear_stretch(image, *percentile_limits(image))


def _vegetation(index: np.ndarray) -> np.ndarray:
    return matplotlib.colormaps["RdYlGn"](np.clip(index / 2 + 0.5, 0, 1))[:, :, :3]


def _busiest(pan: np.ndarray, side: int) -> tuple[slice, slice]:
    """Crop with the most contrast, so that the zoom shows something worth seeing."""
    best, where = -1.0, (0, 0)
    for row in range(0, pan.shape[0] - side + 1, side):
        for col in range(0, pan.shape[1] - side + 1, side):
            spread = float(pan[row : row + side, col : col + side].std())
            if spread > best:
                best, where = spread, (row, col)
    return tuple(slice(w, w + side) for w in where)


def _overview(run: PipelineRun, folder: Path) -> str:
    get = run.results.get
    fig, axes = _figure(5)
    _show(
        axes,
        [
            ("PAN", _grey(get("pan"))),
            ("MS, interpolated", _colour(run, get("interpolated"))),
            ("Sharpened", _colour(run, get("sharpened"))),
            ("Picture (display only)", get("picture")),
            ("NDVI, red -1 to green +1", _vegetation(get("ndvi"))),
        ],
    )
    return _save(fig, folder / "overview.png")


def _zoom(run: PipelineRun, folder: Path) -> str:
    get = run.results.get
    cut = _busiest(get("pan"), min(ZOOM, *get("pan").shape))
    fig, axes = _figure(5)
    _show(
        axes,
        [
            ("PAN", _grey(get("pan"))[cut]),
            ("MS, interpolated", _colour(run, get("interpolated"))[cut]),
            ("Sharpened", _colour(run, get("sharpened"))[cut]),
            ("Picture (display only)", get("picture")[cut]),
            ("NDVI", _vegetation(get("ndvi"))[cut]),
        ],
    )
    return _save(fig, folder / "zoom.png")


def _checks(run: PipelineRun, folder: Path) -> str:
    """Spectrum with the patterns found, and the position of every band."""
    fig, (left, right) = _figure(2, width=5.2, height=4.4)
    amplitude = np.fft.fftshift(analysis_amplitude(run.results.get("pan_as_delivered"))[0])
    left.imshow(_grey(np.log1p(amplitude)), cmap="gray", extent=(-0.5, 0.5, 0.5, -0.5))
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
            colour = "#f47230" if shift.matters(threshold) else "#00891a"
            right.errorbar(
                shift.size, row, xerr=shift.error, fmt="o", color=colour, ms=7, capsize=3
            )
    right.axvline(threshold, color="black", lw=1, ls="--")
    right.set_yticks(range(len(names)), names)
    right.set_ylim(len(names) - 0.4, -0.6)
    right.set_xlim(left=-0.02, right=max(right.get_xlim()[1], 1.5 * threshold))
    right.set_xlabel("shift, MS pixels (dashed: correct above this)")
    right.set_title("Position of every band", fontsize=10)
    right.spines[["top", "right"]].set_visible(False)
    return _save(fig, folder / "checks.png")


def _damage_figure(test: DamageTest, folder: Path) -> str:
    clean, ignored, repaired = (
        r.results.get("sharpened") for r in (test.clean, test.ignored, test.repaired)
    )
    cut = _busiest(test.clean.results.get("pan"), min(ZOOM, *clean.shape[:2]))
    errors = [x.mean(axis=2) - clean.mean(axis=2) for x in (ignored, repaired)]
    scale = float(np.percentile(np.abs(errors[0]), 99)) or 1.0
    fig, axes = _figure(5)
    _show(
        axes,
        [
            ("Clean region, sharpened", _colour(test.clean, clean)[cut]),
            ("Damaged, not corrected", _colour(test.clean, ignored)[cut]),
            ("Damaged, corrected", _colour(test.clean, repaired)[cut]),
            (
                f"Error, not corrected (±{scale:.4f})",
                np.clip(0.5 + errors[0] / scale / 2, 0, 1)[cut],
            ),
            ("Error, corrected (same scale)", np.clip(0.5 + errors[1] / scale / 2, 0, 1)[cut]),
        ],
    )
    return _save(fig, folder / "damage_test.png")


def _score_rows(run: PipelineRun) -> list[dict[str, Any]]:
    scores = run.results.get("scores")
    rows = []
    for scale, entries in (("reduced", REDUCED), ("full", FULL)):
        for name, meaning, low in entries:
            before, after = (scores[scale][k][name] for k in ("interpolated", "sharpened"))
            if before is not None:
                rows.append(
                    {
                        "scale": scale,
                        "score": name,
                        "meaning": meaning,
                        "best": "low" if low else "high",
                        "interpolated": before,
                        "sharpened": after,
                    }
                )
    return rows


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]


def _report(run: PipelineRun, test: DamageTest | None, record: dict, figures: dict) -> str:
    tile = run.tile
    row, col, height, width = tile.ms_window
    lines = [
        f"# Analysis-ready product: {record['product']}",
        "",
        f"{run.sensor.description}. Region: {height} x {width} MS pixels from row {row}, column "
        f"{col}. Processed in {run.seconds:.0f} s.",
        "",
        f"![Overview](figures/{figures['overview']})",
        "",
        f"![Zoom](figures/{figures['zoom']})",
        "",
        "## What each stage found",
        "",
    ]
    lines += _table(
        ["Stage", "Question", "Result", "Finding", "Seconds"],
        [
            [
                f"{s.key} {s.title}",
                s.question,
                s.outcome.status,
                s.outcome.summary,
                f"{s.seconds:.1f}",
            ]
            for s in run.stages
        ],
    )
    lines += [
        "Stages 2 to 4 correct the data only when their measurement asks for it. Stage 6 makes a "
        "picture for people: nothing is measured on it.",
        "",
        f"![Checks](figures/{figures['checks']})",
        "",
        "## Scores",
        "",
        "*Reduced* scores come from a degraded copy of the region whose right answer is the "
        "delivered MS image; *full* scores check the product itself, without a right answer.",
        "",
    ]
    lines += _table(
        ["Scale", "Score", "Meaning", "Best", "Interpolated", "Sharpened"],
        [
            [
                r["scale"],
                r["score"],
                r["meaning"],
                r["best"],
                f"{r['interpolated']:.3f}",
                f"{r['sharpened']:.3f}",
            ]
            for r in _score_rows(run)
        ],
    )
    if test is not None:
        damage = record["damage_test"]["damage"]
        found = record["damage_test"]["found"]
        lines += [
            "## Damage and repair",
            "",
            f"A periodic pattern of {damage['stripe_percent']:g}% of the PAN's spread was added, "
            f"and the band `{damage['band']}` displaced by {damage['shift'][0]:+g} (down) and "
            f"{damage['shift'][1]:+g} (right) MS pixels. The pipeline found:",
            "",
            f"* {test.repaired.stage('S2').outcome.summary}",
            f"* {test.repaired.stage('S4').outcome.summary} Measured displacement: "
            + (
                "; ".join(f"`{b}` {d:+.2f}, {r:+.2f}" for b, (d, r) in found["alignment"].items())
                or "none"
            )
            + ".",
            "",
            f"![Damage and repair](figures/{figures['damage']})",
            "",
        ]
        names = list(test.scores["corrected"])
        lines += _table(
            ["Against the clean result", *names],
            [[k, *(f"{v[n]:.2f}" for n in names)] for k, v in test.scores.items()],
        )
    scene = record.get("scene")
    if scene:
        lines += ["## Whole scene", "", scene["summary"], ""]
    return "\n".join(lines)


def save_run(
    run: PipelineRun,
    folder: str | Path,
    *,
    product: str,
    test: DamageTest | None = None,
    scene: dict[str, Any] | None = None,
) -> Path:
    """Write a run folder and return the path of its report."""
    folder = Path(folder)
    images, products = folder / "figures", folder / "products"
    for path in (images, products):
        path.mkdir(parents=True, exist_ok=True)

    figures = {
        "overview": _overview(run, images),
        "zoom": _zoom(run, images),
        "checks": _checks(run, images),
    }
    if test is not None:
        figures["damage"] = _damage_figure(test, images)

    tile = run.tile
    place = {"transform": tile.pan.transform, "crs": tile.pan.crs}
    stack, names = all_bands(tile, run.results.get("sharpened"), run.results.get("fine_bands"))
    write_geotiff(products / "sharpened.tif", Raster(stack, tuple(names), **place), dtype="float32")
    write_geotiff(
        products / "ndvi.tif", Raster(run.results.get("ndvi"), ("ndvi",), **place), dtype="float32"
    )
    write_image(products / "picture.png", to_uint8(run.results.get("picture")))

    rows = _score_rows(run)
    with (folder / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    record = provenance(
        product=product,
        sensor=tile.sensor,
        ms_window=list(tile.ms_window),
        seconds=round(run.seconds, 1),
        bands=names,
        stages=[s.as_dict() for s in run.stages],
    )
    if test is not None:
        record["damage_test"] = test.as_dict()
    if scene is not None:
        record["scene"] = scene
    (folder / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    save_config(run.config, folder / "config.yaml")
    report = folder / "report.md"
    report.write_text(_report(run, test, record, figures), encoding="utf-8")
    return report
