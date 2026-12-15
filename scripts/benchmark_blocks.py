"""Process a full satellite scene with the block engine and report time and memory.

Runs on the PAN band of a product:

1. a two-pass statistics pass (exact 16-bit histogram and moments of every valid pixel);
2. a Gaussian smoothing pass, a simple local operation that stands for any filter, written as a
   full-size GeoTIFF.

Example::

    python scripts/benchmark_blocks.py --product-dir data/raw/spot6_la_crau_2024 --workers 8

Results are appended to ``experiments/results/block_benchmark.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import psutil
from scipy import ndimage

from ipstudio.core.blocks import DEFAULT_BLOCK_SIZE, BlockOperation, default_workers
from ipstudio.core.logging_setup import configure_logging, get_logger, log_event
from ipstudio.core.paths import CONFIG_DIR, EXPERIMENTS_DIR, PROCESSED_DIR
from ipstudio.core.planning import ExecutionPlan
from ipstudio.core.statistics import HistogramAccumulator, MomentsAccumulator
from ipstudio.io.block_io import RasterSource, process_raster, reduce_raster
from ipstudio.io.overview import detect_sensor
from ipstudio.io.sensors import find_band_file, load_sensors

SIGMA = 2.0
TRUNCATE = 4.0


class PeakMemory:
    """Sample this process's resident memory in a background thread and keep the peak."""

    def __init__(self, interval: float = 0.1) -> None:
        self.peak = 0
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> PeakMemory:
        self.peak = psutil.Process().memory_info().rss
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        process = psutil.Process()
        while not self._stop.is_set():
            self.peak = max(self.peak, process.memory_info().rss)
            time.sleep(self._interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--product-dir", type=Path, required=True, help="Delivered product with a PAN band."
    )
    parser.add_argument(
        "--workers", type=int, default=default_workers(), help="Threads (default: %(default)s)."
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=DEFAULT_BLOCK_SIZE,
        help="Block side in pixels (default: %(default)s).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROCESSED_DIR / "full_scene",
        help="Folder of the smoothed GeoTIFF (default: data/processed/full_scene).",
    )
    args = parser.parse_args()

    configure_logging("INFO")
    logger = get_logger("scripts.benchmark_blocks")
    sensors = load_sensors(CONFIG_DIR / "sensors.yaml")
    sensor_key = detect_sensor(args.product_dir, sensors)
    if sensor_key is None:
        raise SystemExit(f"No sensor definition matches {args.product_dir}.")
    sensor = sensors[sensor_key]
    if not sensor.has_native_pan:
        raise SystemExit("This benchmark runs on a native PAN band.")
    pan_path = find_band_file(args.product_dir, sensor.pan)

    def progress_logger(stage: str):
        def report(done: int, total: int) -> None:
            if done == total or done % max(1, total // 10) == 0:
                log_event(logger, "progress", stage=stage, blocks=f"{done}/{total}")

        return report

    record = {"sensor": sensor_key, "workers": args.workers, "block_size": args.block_size}
    with RasterSource(pan_path, band_names=["pan"]) as source:
        height, width = source.shape
        record.update(height=height, width=width, megapixels=round(height * width / 1e6, 1))
        log_event(logger, "scene", sensor=sensor_key, shape=(height, width))

        hist = HistogramAccumulator(1, nodata=sensor.nodata)
        moments = MomentsAccumulator(1, nodata=sensor.nodata)

        def update(block):
            hist.update(block)
            moments.update(block)

        start = time.perf_counter()
        with PeakMemory() as memory:
            reduce_raster(
                source,
                update,
                block_size=args.block_size,
                workers=args.workers,
                progress=progress_logger("statistics"),
            )
        p2, p50, p98 = hist.percentiles([2, 50, 98])[0]
        record["statistics"] = {
            "seconds": round(time.perf_counter() - start, 1),
            "peak_rss_gb": round(memory.peak / 1e9, 2),
            "valid_pixels": int(moments.count),
            "mean": round(float(moments.mean[0]), 2),
            "p2_p50_p98": [float(p2), float(p50), float(p98)],
        }

        halo = int(TRUNCATE * SIGMA + 0.5)
        operation = BlockOperation(
            lambda a: ndimage.gaussian_filter(a, SIGMA, mode="reflect", truncate=TRUNCATE),
            halo=halo,
            name=f"gaussian_sigma{SIGMA}",
        )
        out_path = args.out_dir / f"{args.product_dir.name}_pan_gaussian.tif"
        with PeakMemory() as memory:
            report, _ = process_raster(
                source,
                operation,
                out_path,
                # The benchmark measures one fixed configuration on purpose, so it bypasses
                # the planner with an explicit blocked plan.
                plan=ExecutionPlan(
                    "blocked",
                    0,
                    0,
                    block_size=args.block_size,
                    workers=args.workers,
                    reason="benchmark",
                ),
                dtype="uint16",
                progress=progress_logger("gaussian"),
            )
        record["gaussian"] = {
            "seconds": round(report.seconds, 1),
            "megapixels_per_second": round(report.megapixels_per_second, 1),
            "peak_rss_gb": round(memory.peak / 1e9, 2),
            "blocks": report.blocks,
            "output_gb": round(out_path.stat().st_size / 1e9, 2),
        }

    log_event(logger, "done", **{k: v for k, v in record.items() if isinstance(v, dict)})
    results = EXPERIMENTS_DIR / "results" / "block_benchmark.jsonl"
    results.parent.mkdir(parents=True, exist_ok=True)
    with results.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
