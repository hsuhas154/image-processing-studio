r"""Fusion study: which way of combining two images keeps the most, and where each one fails.

``multifocus``: every sensor's PAN, red band, near-infrared band and true colour (Sentinel-2:
its 10 m bands) is turned into a pair of images, each sharp where the other is blurred
(``fusion.pairs``), for three blur widths, two region layouts and three noise levels. Each
method fuses the pair and is scored against the sharp scene (PSNR, SSIM, edge preservation) and
without it (edge transfer ``Q^{AB/F}``, information transfer). The gain is the PSNR above the
better of the two inputs.

``levels``: how deep the transform must go for a given blur (a trous and DWT, 1 to 6 levels).

``shift``: how much the result changes when both inputs move by one pixel, in percent of the
scene's 2 to 98 percentile spread.

``bands``: a real pair without a reference. The red and near-infrared bands of every sensor,
each scaled by its spread, are fused into one image; what each band contributed is measured.

Cases are independent and run in parallel processes, one linear-algebra thread each.

Examples::

    python scripts/fusion_study.py
    python scripts/fusion_study.py --part bands
"""

from __future__ import annotations

import argparse
import csv
import itertools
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

from ipstudio.evaluation.fusion_metrics import edge_transfer, information_transfer
from ipstudio.evaluation.image_quality import edge_preservation_index, psnr, ssim
from ipstudio.features.edges import scaled_bands
from ipstudio.fusion.methods import METHODS, fuse
from ipstudio.fusion.pairs import LAYOUTS, multifocus_pair
from ipstudio.fusion.pca_fusion import pca_weights
from ipstudio.fusion.wavelet_fusion import shift_sensitivity
from ipstudio.io.samples import available_tiles
from ipstudio.io.tiling import load_tile_pair
from ipstudio.visualization.display import linear_stretch, percentile_limits
from ipstudio.visualization.plots import label_collisions

REPO_ROOT = Path(__file__).resolve().parents[1]
FUSE = {name: partial(fuse, method=name) for name in METHODS}
COLOURS = ["#8a8a8a", "#f2a600", "#ee7fac", "#f47230", "#00b894", "#257de0"]
BLURS = (1.0, 2.0, 4.0)
NOISES = (0.0, 1.0, 3.0)  # percent of the scene's 2 to 98 percentile spread
LEVELS = (1, 2, 3, 4, 5, 6)
SIDE = 512
TRUE_COLOUR = ("red", "green", "blue")
PARTS = ("multifocus", "levels", "shift", "bands")


def central(image: np.ndarray, side: int = SIDE) -> np.ndarray:
    top, left = (max((s - side) // 2, 0) for s in image.shape[:2])
    return image[top : top + side, left : left + side]


def scenes() -> dict[tuple[str, str], np.ndarray]:
    """``(sensor, component) -> image`` for every tile."""
    found = {}
    for folder, name in available_tiles():
        pair = load_tile_pair(folder, name)
        colour = pair.hr_bands if pair.hr_bands is not None else pair.ms
        data = np.asarray(colour.data, dtype=np.float64)
        bands = {b: data[:, :, k] for k, b in enumerate(colour.band_names)}
        sensor = folder.name
        found[sensor, "PAN"] = central(np.asarray(pair.pan.data, dtype=np.float64))
        found[sensor, "red"] = central(bands["red"])
        found[sensor, "nir"] = central(bands["nir"])
        found[sensor, "true colour"] = central(np.dstack([bands[b] for b in TRUE_COLOUR]))
    return found


def spread(image: np.ndarray) -> float:
    low, high = np.percentile(image, [2, 98])
    return float(high - low)


_SCENES: dict[tuple[str, str], np.ndarray] = {}


def _start_worker() -> None:
    threadpool_limits(1)
    _SCENES.update(scenes())


def multifocus_case(key: tuple[str, str], blur: float, layout: str, noise: float) -> list[dict]:
    scene = _SCENES[key]
    pair = multifocus_pair(scene, blur=blur, layout=layout, noise=noise / 100 * spread(scene))
    best_input = max(psnr(pair.truth, image) for image in pair.images)
    rows = []
    for method in METHODS:
        fused = FUSE[method](pair.images)
        value = psnr(pair.truth, fused)
        rows.append(
            {
                "sensor": key[0],
                "component": key[1],
                "blur": blur,
                "layout": layout,
                "noise_percent": noise,
                "method": method,
                "psnr": value,
                "gain": value - best_input,
                "ssim": ssim(pair.truth, fused),
                "edge_preservation": edge_preservation_index(pair.truth, fused),
                "edge_transfer": edge_transfer(pair.images, fused),
                "information": information_transfer(pair.images, fused),
            }
        )
    return rows


def levels_case(key: tuple[str, str], blur: float, levels: int) -> list[dict]:
    pair = multifocus_pair(_SCENES[key], blur=blur)
    best_input = max(psnr(pair.truth, image) for image in pair.images)
    return [
        {
            "sensor": key[0],
            "component": key[1],
            "blur": blur,
            "levels": levels,
            "transform": name,
            "gain": psnr(pair.truth, fuse(pair.images, f"{name}, energy", levels=levels))
            - best_input,
        }
        for name in ("a trous", "DWT")
    ]


def shift_case(key: tuple[str, str]) -> list[dict]:
    scene = _SCENES[key]
    pair = multifocus_pair(scene, blur=2.0)
    return [
        {
            "sensor": key[0],
            "component": key[1],
            "method": method,
            "change_percent": 100 * shift_sensitivity(FUSE[method], pair.images) / spread(scene),
        }
        for method in METHODS
    ]


def bands_case(sensor: str) -> list[dict]:
    stacked = scaled_bands(np.dstack([_SCENES[sensor, "red"], _SCENES[sensor, "nir"]]))
    pair = [stacked[:, :, 0], stacked[:, :, 1]]
    rows = []
    for method in METHODS:
        fused = FUSE[method](pair)
        rows.append(
            {
                "sensor": sensor,
                "correlation": float(np.corrcoef(pair[0].ravel(), pair[1].ravel())[0, 1]),
                "pca_weight_red": float(pca_weights(pair)[0]),
                "method": method,
                "edge_transfer": edge_transfer(pair, fused),
                "edges_of_red": edge_transfer(pair[:1], fused),
                "edges_of_nir": edge_transfer(pair[1:], fused),
                "information": information_transfer(pair, fused),
            }
        )
    return rows


def run_cases(part: str, cases: list[tuple], workers: int) -> list[dict]:
    """Run the cases in parallel, reporting progress; rows come back in case order."""
    work = {
        "multifocus": multifocus_case,
        "levels": levels_case,
        "shift": shift_case,
        "bands": bands_case,
    }[part]
    start, results = time.perf_counter(), {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_start_worker) as pool:
        futures = {pool.submit(work, *case): k for k, case in enumerate(cases)}
        for done, future in enumerate(as_completed(futures), start=1):
            results[futures[future]] = future.result()
            if done % max(1, len(cases) // 6) == 0 or done == len(cases):
                spent = time.perf_counter() - start
                left = spent / done * (len(cases) - done)
                print(f"  {part}: {done}/{len(cases)}, {spent:.0f} s, about {left:.0f} s left")
    return [row for k in sorted(results) for row in results[k]]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(rows: list[dict], column: str, **where) -> float:
    return float(
        np.mean([r[column] for r in rows if all(r[k] == v for k, v in where.items())] or [np.nan])
    )


def save(fig, path: Path) -> None:
    problems = label_collisions(fig)
    if problems:
        raise RuntimeError(f"{path.name}: {problems}")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report_multifocus(rows: list[dict], out: Path) -> None:
    print("\nPSNR gain over the better input (dB), mean of all sensors, components and layouts")
    heads = [(b, n) for n in NOISES for b in BLURS]
    print(f"{'method':18s}" + "".join(f"  b{b:g} n{n:g}%" for b, n in heads))
    for method in METHODS:
        cells = [mean(rows, "gain", method=method, blur=b, noise_percent=n) for b, n in heads]
        print(f"{method:18s}" + "".join(f"{c:+9.2f}" for c in cells))
    sensors = sorted({r["sensor"] for r in rows})
    print("\nWithout noise, mean of blurs and layouts: PSNR gain by component")
    components = ["PAN", "red", "nir", "true colour"]
    print(f"{'sensor':16s}{'method':18s}" + "".join(f"{c:>13s}" for c in components) + "   Q(AB/F)")
    for sensor in sensors:
        for method in METHODS:
            where = {"sensor": sensor, "method": method, "noise_percent": 0.0}
            cells = [mean(rows, "gain", component=c, **where) for c in components]
            transfer = mean(rows, "edge_transfer", **where)
            print(f"{sensor:16s}{method:18s}" + "".join(f"{c:+13.2f}" for c in cells), end="")
            print(f"{transfer:10.3f}")
    clean = [r for r in rows if r["noise_percent"] == 0]
    for layout in LAYOUTS:
        best = {m: mean(clean, "gain", method=m, layout=layout) for m in METHODS}
        print(f"{layout}: " + ", ".join(f"{m} {v:+.1f}" for m, v in best.items()))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, layout="constrained")
    for ax, noise in zip(axes, NOISES, strict=True):
        for (method, colour), offset in zip(
            zip(METHODS, COLOURS, strict=True), np.linspace(-0.36, 0.36, 6), strict=True
        ):
            gains = [mean(rows, "gain", method=method, blur=b, noise_percent=noise) for b in BLURS]
            at = np.arange(3) + offset
            ax.bar(at, gains, width=0.12, color=colour, label=method)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(3), [f"{b:g}" for b in BLURS])
        ax.set_xlabel("blur of the soft part (px)")
        ax.set_title(f"noise {noise:g}% of the scene's spread", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("PSNR gain over the better input (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=6)
    save(fig, out / "multifocus_gain.png")


def report_levels(rows: list[dict], out: Path) -> None:
    print("\nPSNR gain (dB) by transform depth, mean of all sensors and components")
    print(f"{'transform':10s} blur" + "".join(f"{n:>8d}" for n in LEVELS))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, transform in zip(axes, ("a trous", "DWT"), strict=True):
        for blur, colour in zip(BLURS, ("#00b894", "#257de0", "#f47230"), strict=True):
            gains = [mean(rows, "gain", transform=transform, blur=blur, levels=n) for n in LEVELS]
            print(f"{transform:10s} {blur:4g}" + "".join(f"{g:+8.2f}" for g in gains))
            ax.plot(LEVELS, gains, "o-", color=colour, ms=4, label=f"blur {blur:g} px")
        ax.set_xlabel("levels")
        ax.set_title(transform, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("PSNR gain over the better input (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, out / "levels.png")


def report_shift(rows: list[dict], _out: Path) -> None:
    print("\nChange of the result when both inputs move by one pixel (RMS, % of the spread)")
    for method in METHODS:
        values = [r["change_percent"] for r in rows if r["method"] == method]
        print(f"{method:18s} mean {np.mean(values):7.4f}   largest {np.max(values):7.4f}")


def report_bands(rows: list[dict], out: Path) -> None:
    print("\nRed and near infrared fused: edges and information carried over")
    print(
        f"{'sensor':16s}{'corr':>6s}{'w red':>7s}  {'method':18s}{'Q':>7s}"
        f"{'red':>7s}{'nir':>7s}{'info':>7s}"
    )
    for r in rows:
        print(
            f"{r['sensor']:16s}{r['correlation']:+6.2f}{r['pca_weight_red']:7.2f}  "
            f"{r['method']:18s}{r['edge_transfer']:7.3f}{r['edges_of_red']:7.3f}"
            f"{r['edges_of_nir']:7.3f}{r['information']:7.3f}"
        )
    found = scenes()
    sensors = sorted({r["sensor"] for r in rows})
    fig, axes = plt.subplots(len(sensors), 4, figsize=(12, 3.2 * len(sensors)))
    for row, sensor in zip(axes, sensors, strict=True):
        stacked = scaled_bands(np.dstack([found[sensor, "red"], found[sensor, "nir"]]))
        pair = [stacked[:, :, 0], stacked[:, :, 1]]
        panels = (pair[0], pair[1], fuse(pair, "average"), fuse(pair))
        for ax, image, title in zip(
            row, panels, ("red", "near infrared", "average", "a trous, energy"), strict=True
        ):
            crop = central(image, 160)
            ax.imshow(linear_stretch(crop, *percentile_limits(crop)), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{sensor}: {title}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    save(fig, out / "red_and_nir.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--part", choices=[*PARTS, "all"], default="all", help="Study to run (default: all)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 1),
        help="Parallel processes (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "experiments" / "results",
        help="Results folder (default: experiments/results).",
    )
    args = parser.parse_args()
    keys = list(scenes())
    if not keys:
        raise SystemExit("No tiles in data/processed: create some with scripts/make_tiles.py.")
    cases = {
        "multifocus": list(itertools.product(keys, BLURS, LAYOUTS, NOISES)),
        "levels": list(itertools.product(keys, BLURS, LEVELS)),
        "shift": [(k,) for k in keys],
        "bands": [(s,) for s in sorted({k[0] for k in keys})],
    }
    out = args.out / f"{datetime.now():%Y%m%d_%H%M%S}_fusion"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "multifocus": report_multifocus,
        "levels": report_levels,
        "shift": report_shift,
        "bands": report_bands,
    }
    for part in PARTS if args.part == "all" else (args.part,):
        rows = run_cases(part, cases[part], args.workers)
        write_csv(out / f"{part}.csv", rows)
        report[part](rows, out)
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
