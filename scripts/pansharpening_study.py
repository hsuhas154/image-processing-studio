r"""Pan-sharpening study: every method on every sensor, at reduced and at full resolution.

Random windows are cut from each full product in ``data/raw`` (tiles in ``data/processed`` stand
in for a product that is missing). For every sensor:

1. the blur between PAN and MS is measured in each window; the median is used for all of them;
2. **reduced resolution** (Wald's protocol): the pair is degraded by its resolution ratio,
   sharpened, and compared with the original MS image: ERGAS, SAM, Q, sCC, PSNR, SSIM and the
   NDVI error;
3. **full resolution**: the real pair is sharpened and checked without a reference: QNR, the
   PAN's detail in the result, and consistency with the MS image.

Everything is in reflectance.
Windows are independent and run in parallel processes, one linear-algebra thread each.

Examples::

    python scripts/pansharpening_study.py
    python scripts/pansharpening_study.py --windows 20 --size 256
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from ipstudio.core.paths import CONFIG_DIR, RAW_DIR
from ipstudio.evaluation.wald import evaluate_full, evaluate_reduced, reduce_pair
from ipstudio.fusion.pansharpening import METHODS, Statistics, apply_method, prepare
from ipstudio.fusion.resolution import Geometry, estimate_blur, nyquist_gain
from ipstudio.io.metadata import reflectance
from ipstudio.io.raster_io import describe_raster
from ipstudio.io.samples import available_tiles
from ipstudio.io.sensors import find_band_file, load_sensors
from ipstudio.io.tiling import TilePair, load_tile_pair, random_windows, read_tile_pair
from ipstudio.visualization.plots import label_collisions

REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = {
    "spot6_7": "spot6_la_crau_2024",
    "pleiades_neo": "pleiades_neo4_2024",
    "landsat8_9_oli": "landsat8_la_crau_2024",
    "sentinel2_l1c": "sentinel2_l1c_la_crau_2024",
}
REDUCED = ("ERGAS", "SAM", "Q", "sCC", "PSNR", "SSIM", "NDVI error")
FULL = ("D_lambda", "D_s", "QNR", "detail", "consistency")
STYLES = {  # colour by family, marker by member
    "Interpolated MS": ("#8a8a8a", "X"),
    "PCA": ("#f47230", "o"),
    "Gram-Schmidt, adaptive": ("#f47230", "s"),
    "PCA + a trous": ("#f2a600", "o"),
    "A trous, additive": ("#257de0", "o"),
    "A trous, proportional": ("#257de0", "s"),
    "DWT, additive": ("#257de0", "^"),
    "MTF filter, additive": ("#008a17", "o"),
    "MTF filter, regression": ("#008a17", "s"),
    "MTF filter, proportional": ("#008a17", "^"),
}


def load(sensor: str, window: tuple[int, int, int, int] | str) -> TilePair:
    """Read a window of the raw product, or a saved tile by its name."""
    if isinstance(window, str):
        folder = next(f for f, n in available_tiles() if n == window)
        return load_tile_pair(folder, window)
    spec = load_sensors(CONFIG_DIR / "sensors.yaml")[sensor]
    return read_tile_pair(RAW_DIR / PRODUCTS[sensor], sensor, spec, window)


def arrays(pair: TilePair) -> tuple[np.ndarray, np.ndarray]:
    """PAN and MS reflectances."""
    return np.squeeze(reflectance(pair.pan)), reflectance(pair.ms)


def usable(pair: TilePair) -> bool:
    return pair.nodata_fraction == 0 and not np.any(pair.pan.data == 0)


def measure(job: tuple) -> tuple[tuple, float, float] | None:
    """Blur between the PAN and the MS image of one window."""
    pair = load(*job)
    if not usable(pair):
        return None
    found = estimate_blur(*arrays(pair), pair.ratio, pair.ms_center_offset_pan_px)
    return None if found.at_limit else (job, found.sigma, found.explained)


def sharpen_all(pan: np.ndarray, ms: np.ndarray, geometry: Geometry):
    """Yield ``(method, result, seconds)`` for every method."""
    start = time.perf_counter()
    prepared = prepare(pan, ms, geometry)
    statistics = Statistics.of(prepared)
    shared = time.perf_counter() - start
    for name in METHODS:
        start = time.perf_counter()
        fused = apply_method(name, prepared, statistics, geometry.ratio)
        yield name, fused, time.perf_counter() - start + shared


def score(job: tuple, sigma: float) -> list[dict]:
    """Every method on one window, at both resolutions."""
    sensor, window = job
    pair = load(sensor, window)
    pan, ms = arrays(pair)
    geometry = Geometry(pair.ratio, pair.ms_center_offset_pan_px, sigma)
    reduced = reduce_pair(pan, ms, geometry)
    rows = {}
    for name, fused, _ in sharpen_all(reduced.pan, reduced.ms, reduced.geometry):
        rows[name] = {"sensor": sensor, "window": str(window), "method": name}
        rows[name] |= evaluate_reduced(reduced, fused, pair.ms.band_names)
    for name, fused, seconds in sharpen_all(pan, ms, geometry):
        rows[name] |= evaluate_full(pan, ms, fused, geometry)
        rows[name]["seconds_per_mpx"] = seconds / (pan.size / 1e6)
    return list(rows.values())


def choose_windows(sensor: str, count: int, size: int, seed: int) -> list[tuple]:
    """Random windows of a raw product, or its saved tiles."""
    folder = RAW_DIR / PRODUCTS[sensor]
    if not folder.is_dir():
        return [(sensor, name) for f, name in available_tiles() if f.name == sensor]
    spec = load_sensors(CONFIG_DIR / "sensors.yaml")[sensor]
    info = describe_raster(find_band_file(folder, spec.ms[0]))
    # Three times as many as needed: some fall on nodata.
    windows = random_windows(info.height, info.width, size, 3 * count, seed, margin=50)
    return [(sensor, window) for window in windows]


def run(pool: ProcessPoolExecutor, work, jobs: list[tuple], label: str) -> list:
    """Run jobs in parallel with progress; results in job order."""
    start, results = time.perf_counter(), {}
    futures = {pool.submit(work, *job): k for k, job in enumerate(jobs)}
    for done, future in enumerate(as_completed(futures), start=1):
        results[futures[future]] = future.result()
        if done % max(1, len(jobs) // 5) == 0 or done == len(jobs):
            spent = time.perf_counter() - start
            left = spent / done * (len(jobs) - done)
            print(f"  {label}: {done}/{len(jobs)}, {spent:.0f} s, about {left:.0f} s left")
    return [results[k] for k in sorted(results)]


def median(rows: list[dict], sensor: str, method: str, column: str) -> float:
    values = [r[column] for r in rows if r["sensor"] == sensor and r["method"] == method]
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else float("nan")


def report(rows: list[dict], sensors: list[str]) -> None:
    for title, columns in (("REDUCED RESOLUTION", REDUCED), ("FULL RESOLUTION", FULL)):
        print(f"\n{title}, median of the windows")
        for sensor in sensors:
            print(f"\n{sensor:26s}" + "".join(f"{c:>12s}" for c in columns))
            for method in METHODS:
                cells = [median(rows, sensor, method, c) for c in columns]
                print(f"  {method:24s}" + "".join(f"{v:12.3f}" for v in cells))
    print("\nseconds per PAN megapixel (one thread, all bands; median of the sensors)")
    for method in METHODS:
        values = [median(rows, s, method, "seconds_per_mpx") for s in sensors]
        print(f"  {method:24s}{np.median(values):8.2f}")


def trade_off(rows: list[dict], sensors: list[str], path: Path) -> None:
    """Colour error against detail, one panel per sensor."""
    fig, axes = plt.subplots(1, len(sensors), figsize=(4 * len(sensors), 4.6), squeeze=False)
    fig.set_layout_engine("constrained")
    for ax, sensor in zip(axes[0], sensors, strict=True):
        for method, (colour, marker) in STYLES.items():
            x, y = (median(rows, sensor, method, c) for c in ("sCC", "ERGAS"))
            ax.plot(x, y, marker, color=colour, ms=8, mec="white", mew=0.8, ls="", label=method)
        ax.set_title(sensor, fontsize=10)
        ax.set_xlabel("sCC: detail (right is better)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("ERGAS: error (down is better)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=9)
    problems = label_collisions(fig)
    if problems:
        raise RuntimeError(f"{path.name}: {problems}")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sensors",
        nargs="+",
        choices=list(PRODUCTS),
        default=list(PRODUCTS),
        help="Sensors to study (default: all four).",
    )
    parser.add_argument("--windows", type=int, default=10, help="Windows per sensor (default: 10).")
    parser.add_argument(
        "--size", type=int, default=384, help="Window side in MS pixels (default: 384)."
    )
    parser.add_argument(
        "--seed", type=int, default=5, help="Seed of the window positions (default: 5)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel processes, about 1 GB each (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "experiments" / "results",
        help="Results folder (default: experiments/results).",
    )
    args = parser.parse_args()
    limit = partial(threadpool_limits, 1)
    with ProcessPoolExecutor(args.workers, initializer=limit) as pool:
        jobs = [
            (job,)
            for s in args.sensors
            for job in choose_windows(s, args.windows, args.size, args.seed)
        ]
        if not jobs:
            raise SystemExit("No products in data/raw and no tiles in data/processed.")
        measured = [m for m in run(pool, measure, jobs, "blur") if m is not None]
        kept, sigmas = [], {}
        print("\nblur between the delivered PAN and MS images")
        for sensor in args.sensors:
            mine = [m for m in measured if m[0][0] == sensor][: args.windows]
            if not mine:
                continue
            kept += mine
            sigmas[sensor] = float(np.median([m[1] for m in mine]))
            ratio = load(*mine[0][0]).ratio
            print(
                f"  {sensor:16s}{len(mine):3d} windows: sigma {sigmas[sensor]:.2f} PAN px, MTF "
                f"{nyquist_gain(sigmas[sensor], ratio):.3f} at the MS Nyquist frequency; the bands "
                f"explain {100 * np.median([m[2] for m in mine]):.1f}% of the degraded PAN"
            )
        tasks = [(m[0], sigmas[m[0][0]]) for m in kept]
        rows = [row for part in run(pool, score, tasks, "methods") for row in part]
    out = args.out / f"{datetime.now():%Y%m%d_%H%M%S}_pansharpening"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report(rows, list(sigmas))
    trade_off(rows, list(sigmas), out / "trade_off.png")
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
