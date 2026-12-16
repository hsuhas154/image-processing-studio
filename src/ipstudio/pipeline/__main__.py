r"""Command line of the analysis-ready pipeline.

Examples::

    python -m ipstudio.pipeline data/raw/spot6_la_crau_2024

    python -m ipstudio.pipeline data/raw/landsat8_la_crau_2024 --window 2000 4330 --damage-test

    python -m ipstudio.pipeline data/raw/spot6_la_crau_2024 --full-scene
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from ipstudio.core.paths import CONFIG_DIR, EXPERIMENTS_DIR
from ipstudio.fusion.pansharpening import METHODS
from ipstudio.fusion.scenes import sharpen_scene
from ipstudio.pipeline.config import PipelineConfig, load_pipeline_config
from ipstudio.pipeline.damage import run_damage_test
from ipstudio.pipeline.report import save_run
from ipstudio.pipeline.runner import PipelineRun, StageRecord, open_region, run_pipeline


def _parse(arguments: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m ipstudio.pipeline",
        description="Turn a delivered PAN and MS pair into a measured, sharp product.",
    )
    parser.add_argument("products", nargs="+", type=Path, help="Product folder(s).")
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_DIR / "pipeline.yaml",
        help="Settings (default: configs/pipeline.yaml).",
    )
    parser.add_argument(
        "--size",
        type=int,
        help="Side of the region, MS pixels (default: region.size of the settings, 512).",
    )
    parser.add_argument(
        "--window",
        type=int,
        nargs=2,
        metavar=("ROW", "COL"),
        help="Top-left corner of the region, MS pixels (default: the middle of the scene).",
    )
    parser.add_argument(
        "--method",
        choices=list(METHODS),
        metavar="METHOD",
        help=f"Pan-sharpening method, one of {', '.join(map(repr, METHODS))} "
        "(default: 'MTF filter, regression').",
    )
    parser.add_argument(
        "--damage-test", action="store_true", help="Also damage the region and repair it."
    )
    parser.add_argument(
        "--full-scene",
        action="store_true",
        help="Also sharpen the whole scene, with the corrections the region needed (large file).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=EXPERIMENTS_DIR / "results",
        help="Results folder; each run gets its own (default: experiments/results).",
    )
    return parser.parse_args(arguments)


def _settings(args: argparse.Namespace) -> PipelineConfig:
    config = load_pipeline_config(args.config)
    region = config.region
    if args.size:
        region = replace(region, size=args.size)
    if args.window:
        region = replace(region, row=args.window[0], col=args.window[1])
    sharpening = config.sharpening
    if args.method:
        sharpening = replace(sharpening, method=args.method)
    return replace(config, region=region, sharpening=sharpening)


def _tell(record: StageRecord, label: str = "") -> None:
    outcome = record.outcome
    print(f"  {label}{record.key} {record.title}: {outcome.status}. {outcome.summary}", flush=True)


def _whole_scene(run: PipelineRun, product: Path, folder: Path) -> dict[str, Any]:
    """Sharpen the whole scene with what the region's run decided, corrections included."""
    stripes = run.stage("S2").outcome
    deblurred = run.stage("S3").outcome.status == "corrected"
    start = time.perf_counter()
    out = folder / "products" / "scene.tif"

    def progress(done: int, total: int) -> None:
        if done % max(1, total // 8) == 0 or done == total:
            spent = time.perf_counter() - start
            left = spent / done * (total - done)
            print(f"  whole scene: {done}/{total} blocks, about {left:.0f} s left", flush=True)

    record = sharpen_scene(
        product,
        run.sensor,
        out,
        method=run.config.sharpening.method,
        strength=run.config.sharpening.strength,
        sigma=run.results.get("geometry").sigma,
        band_shifts=run.results.get("alignment").corrections
        if run.stage("S4").outcome.status == "corrected"
        else None,
        stripes=stripes.numbers["frequencies"] if stripes.status == "corrected" else None,
        region_side=max(run.tile.pan_window[2:]),
        deblur=run.results.get("deblurring") if deblurred else None,
        progress=progress,
        note=lambda line: print(f"  whole scene: {line}", flush=True),
    )
    seconds = time.perf_counter() - start
    height, width = record["shape"]
    corrected = [
        name
        for name, done in (("stripes removed", record["stripes"]), ("PAN deblurred", deblurred))
        if done
    ]
    summary = (
        f"`products/scene.tif`: {height} x {width} pixels, {len(record['bands'])} bands, "
        f"{out.stat().st_size / 1e9:.1f} GB, made in {seconds:.0f} s"
        f"{' (' + ', '.join(corrected) + ', as in the region)' if corrected else ''}. "
        "Reflectance is stored "
        f"multiplied by {record['reflectance_scale']:g}; 0 marks missing data. How much detail "
        "each band gets is measured on the whole scene here, so values differ a little from the "
        "region's own product."
    )
    return {"made": True, "summary": summary, "seconds": round(seconds, 1), **record}


def main(arguments: list[str] | None = None) -> int:
    """Run the pipeline on every product given."""
    args = _parse(arguments)
    config = _settings(args)
    for product in args.products:
        if not product.is_dir():
            print(f"{product} is not a folder.", file=sys.stderr)
            return 2
        tile, sensor = open_region(product, config.region)
        row, col, height, width = tile.ms_window
        print(f"\n{product.name}: {sensor.description}")
        print(f"  region: {height} x {width} MS pixels from row {row}, column {col}")
        run = run_pipeline(tile, sensor, config, progress=_tell)
        test = None
        if args.damage_test:
            test = run_damage_test(
                tile,
                sensor,
                config,
                clean=run,
                progress=lambda label, record: (
                    _tell(record, f"[{label}] ") if record.key in ("S2", "S4") else None
                ),
            )
            for label, scores in test.scores.items():
                values = ", ".join(f"{k} {v:.2f}" for k, v in scores.items())
                print(f"  against the clean result, {label}: {values}")
        folder = args.out / f"{datetime.now():%Y%m%d_%H%M%S}_pipeline_{tile.sensor}"
        folder.mkdir(parents=True, exist_ok=True)
        scene = _whole_scene(run, product, folder) if args.full_scene else None
        report = save_run(run, folder, product=product.name, test=test, scene=scene)
        print(f"  report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
