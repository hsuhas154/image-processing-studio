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
from dataclasses import replace
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from ipstudio.core.config import save_config
from ipstudio.core.provenance import provenance
from ipstudio.core.types import Raster
from ipstudio.io.image_io import write_image
from ipstudio.io.raster_io import write_geotiff
from ipstudio.pipeline.config import RegionSettings
from ipstudio.pipeline.damage import DamageTest
from ipstudio.pipeline.figures import (
    checks_figure,
    damage_panels,
    overview_panels,
    panel_figure,
    zoom_panels,
)
from ipstudio.pipeline.runner import PipelineRun
from ipstudio.pipeline.stages import all_bands
from ipstudio.visualization.display import to_uint8
from ipstudio.visualization.plots import label_collisions

__all__ = ["FULL", "REDUCED", "save_run", "score_rows"]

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


def _save(fig: Figure, path: Path) -> str:
    problems = label_collisions(fig)
    if problems:
        raise RuntimeError(f"{path.name}: {problems}")
    fig.savefig(path, dpi=130)
    return path.name


def score_rows(run: PipelineRun) -> list[dict[str, Any]]:
    """List the scores of a run, before and after sharpening, with what each means."""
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
            for r in score_rows(run)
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
        "overview": _save(panel_figure(overview_panels(run)), images / "overview.png"),
        "zoom": _save(panel_figure(zoom_panels(run)), images / "zoom.png"),
        "checks": _save(checks_figure(run), images / "checks.png"),
    }
    if test is not None:
        figures["damage"] = _save(panel_figure(damage_panels(test)), images / "damage_test.png")

    tile = run.tile
    place = {"transform": tile.pan.transform, "crs": tile.pan.crs}
    stack, names = all_bands(tile, run.results.get("sharpened"), run.results.get("fine_bands"))
    write_geotiff(products / "sharpened.tif", Raster(stack, tuple(names), **place), dtype="float32")
    write_geotiff(
        products / "ndvi.tif", Raster(run.results.get("ndvi"), ("ndvi",), **place), dtype="float32"
    )
    write_image(products / "picture.png", to_uint8(run.results.get("picture")))

    rows = score_rows(run)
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
    row, col, size, _ = tile.ms_window  # the region used, also when the settings left it open
    placed = RegionSettings(size=size, row=row, col=col)
    save_config(replace(run.config, region=placed), folder / "config.yaml")
    report = folder / "report.md"
    report.write_text(_report(run, test, record, figures), encoding="utf-8")
    return report
