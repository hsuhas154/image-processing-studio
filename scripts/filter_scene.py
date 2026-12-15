r"""Apply a frequency-domain preset to a full raster with the block engine.

Input is either a single raster file (GeoTIFF or JP2, any band count) or a delivered product
folder, from which the PAN, MS or high-resolution component is taken. The output is a
float32 GeoTIFF with the input's georeferencing, plus a JSON record of the preset, its reach,
timings, execution plan and code revision.

Execution follows the shared memory policy (``configs/processing.yaml``): the input is
processed whole when it fits the budget and in blocks otherwise, exactly as in the app.

Examples::

    python scripts/filter_scene.py --product-dir data/raw/<product> --preset <preset>

    python scripts/filter_scene.py --product-dir data/raw/spot6_la_crau_2024 \
        --component pan --preset highboost_gaussian

    python scripts/filter_scene.py --input data/processed/spot6_7/tile_ms.tif \
        --preset gaussian_lowpass
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from ipstudio.core.logging_setup import configure_logging, get_logger, log_event
from ipstudio.core.paths import CONFIG_DIR, PROCESSED_DIR
from ipstudio.core.planning import load_memory_policy, plan_execution
from ipstudio.core.provenance import provenance
from ipstudio.frequency.presets import load_fft_settings, load_presets, to_block_operation
from ipstudio.io.block_io import RasterSource, process_raster
from ipstudio.io.overview import detect_sensor
from ipstudio.io.sensors import find_band_file, load_sensors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Raster file to filter.")
    source.add_argument("--product-dir", type=Path, help="Delivered product folder.")
    parser.add_argument(
        "--component",
        choices=["pan", "ms", "hr"],
        default="pan",
        help="Product component (pan: PAN band, ms: MS bands, hr: synthetic-PAN source bands).",
    )
    parser.add_argument("--preset", required=True, help="Preset name in the filters file.")
    parser.add_argument(
        "--filters",
        type=Path,
        default=CONFIG_DIR / "filters.yaml",
        help="File of presets (default: configs/filters.yaml).",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        default=CONFIG_DIR / "fft.yaml",
        help="Frequency-domain settings (default: configs/fft.yaml).",
    )
    parser.add_argument(
        "--representation",
        choices=["luminance", "per_band"],
        default=None,
        help="Colour handling for 3-band inputs (default from fft.yaml).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output GeoTIFF (default: in data/processed/filtered).",
    )
    parser.add_argument(
        "--memory-gb",
        type=float,
        default=None,
        help="Override the memory budget of configs/processing.yaml.",
    )
    parser.add_argument(
        "--strategy",
        choices=["auto", "whole", "blocked"],
        default="auto",
        help="auto (default): the shared planner decides, as in the app.",
    )
    return parser.parse_args()


def open_source(args: argparse.Namespace) -> tuple[RasterSource, str]:
    """Build the raster source and a short name for the output file."""
    if args.input is not None:
        return RasterSource(args.input), args.input.stem
    sensors = load_sensors(CONFIG_DIR / "sensors.yaml")
    key = detect_sensor(args.product_dir, sensors)
    if key is None:
        raise SystemExit(f"No sensor definition matches {args.product_dir}.")
    sensor = sensors[key]
    if args.component == "ms":
        files = sensor.ms
    elif args.component == "hr" and not sensor.has_native_pan:
        files = sensor.pan_synthesis.files
    elif args.component == "pan" and sensor.has_native_pan:
        files = [sensor.pan]
    else:
        raise SystemExit(f"Component '{args.component}' is not available for sensor {key}.")
    paths = [find_band_file(args.product_dir, f) for f in files]
    if len(set(paths)) == 1 and len(files) == 1:
        source = RasterSource(paths[0], band_names=files[0].bands)
    else:
        source = RasterSource(
            paths,
            bands=[[i + 1 for i in range(len(f.bands))] for f in files],
            band_names=[b for f in files for b in f.bands],
        )
    return source, f"{args.product_dir.name}_{args.component}"


def main() -> None:
    args = parse_args()
    configure_logging("INFO")
    logger = get_logger("scripts.filter_scene")
    settings = load_fft_settings(args.settings)
    presets = load_presets(args.filters)
    if args.preset not in presets:
        raise SystemExit(f"Unknown preset '{args.preset}'. Available: {sorted(presets)}.")
    preset = presets[args.preset]
    operation = preset.build()
    representation = args.representation or settings.representation

    source, stem = open_source(args)
    with source:
        block_op = to_block_operation(
            operation, representation=representation, tolerance=settings.tolerance, name=args.preset
        )
        out = args.out or PROCESSED_DIR / "filtered" / f"{stem}_{args.preset}.tif"
        policy = load_memory_policy()
        if args.memory_gb is not None:
            policy = replace(policy, memory_budget_gb=args.memory_gb)
        plan = plan_execution(
            source.shape,
            source.n_bands,
            block_op,
            policy,
            read_bytes_per_pixel=8.0 * source.n_bands,
            force=None if args.strategy == "auto" else args.strategy,
        )
        log_event(
            logger,
            "start",
            preset=args.preset,
            reach=block_op.halo,
            shape=source.shape,
            bands=source.n_bands,
            plan=plan.summary,
        )

        def progress(done: int, total: int) -> None:
            if done == total or done % max(1, total // 10) == 0:
                log_event(logger, "progress", blocks=f"{done}/{total}")

        report, plan = process_raster(
            source, block_op, out, plan=plan, dtype="float32", progress=progress
        )

    record = provenance(
        preset_name=args.preset,
        preset=asdict(preset),
        representation=representation,
        reach_pixels=block_op.halo,
        tolerance=settings.tolerance,
        source=[str(p) for p in source.paths],
        output=str(out),
        shape=list(source.shape),
        plan=plan.as_dict(),
        blocks=report.blocks,
        seconds=round(report.seconds, 2),
        megapixels_per_second=round(report.megapixels_per_second, 1),
    )
    out.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    log_event(logger, "done", output=out, seconds=record["seconds"], reach=block_op.halo)


if __name__ == "__main__":
    main()
