r"""Restoration study: inverse, Wiener and constrained least squares across blurs and noise.

Each case takes a 512 x 512 crop of a satellite tile as the true scene, blurs it (circular
convolution, the model all filters invert exactly), adds white noise at a blurred-signal-to-noise
ratio (BSNR), and restores it with every method:

* naive inverse; best thresholded inverse (over 15 thresholds); best radially limited inverse
  (over 8 cutoffs, with a small threshold);
* Wiener with a constant ``K`` over 25 values (the curve: PSNR at every value, SSIM at every
  second one) and its best value;
* Wiener automatic (noise and power-law spectrum read from the image; nothing tuned) and with
  the true scene's spectrum (the ideal, unattainable in practice);
* constrained least squares (gamma matched to the estimated noise).

"Best" settings are chosen by PSNR against the true scene, so they are upper bounds for a hand-tuned
method; the automatic methods never see it. Scores: PSNR and SSIM (data range: the scene's
span) and the edge-preservation index.

Cases are independent and run in parallel processes, one linear-algebra thread each. The work is
FFTs and Gaussian blurs over whole 512 x 512 arrays, limited by memory bandwidth rather than by
cores: on the 16-core development machine 12 processes were fastest (24 cases: 8 processes
9.5 s, 12 processes 8.4 s, 16 processes 10.1 s, 24 processes 14.7 s). Results go
to ``experiments/results/<timestamp>_restoration_study/``: ``cases.csv`` (one row per case and
method), ``k_curves.csv``, ``summary.json`` and three figures (``--plot-only FOLDER`` redraws
them): PSNR against ``K``, every method against the noise level, and a visual example.

Example::

    python scripts/restoration_study.py --seeds 3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ipstudio.evaluation.image_quality import edge_preservation_index, psnr, ssim
from ipstudio.io.samples import available_tiles, load_tile_pair
from ipstudio.restoration.degradation import (
    Blur,
    defocus_psf,
    degrade,
    motion_psf,
    noise_sigma_for_bsnr,
)
from ipstudio.restoration.inverse_filter import inverse_filter
from ipstudio.restoration.wiener import constrained_least_squares, wiener_filter
from ipstudio.visualization.plots import label_collisions, label_line_ends

REPO_ROOT = Path(__file__).resolve().parents[1]
CROP = 512
BLURS = {
    "sensor (MTF 0.15)": lambda: Blur.from_mtf(0.15),
    "motion 9 px at 30 deg": lambda: Blur(psf=motion_psf(9, 30)),
    "defocus radius 3": lambda: Blur(psf=defocus_psf(3)),
}
K_VALUES = np.geomspace(1e-6, 1.0, 25)
THRESHOLDS = np.geomspace(1e-3, 0.5, 15)
CUTOFFS = np.linspace(0.1, 0.45, 8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--bsnr",
        type=float,
        nargs="+",
        default=[50.0, 40.0, 30.0, 20.0],
        help="Blurred-signal-to-noise ratios, dB (default: 50 40 30 20).",
    )
    parser.add_argument("--seeds", type=int, default=3, help="Noise seeds per case (default: 3).")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, os.cpu_count()),
        help="Parallel processes (default: %(default)s).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "experiments" / "results",
        help="Results folder (default: experiments/results).",
    )
    parser.add_argument(
        "--plot-only", type=Path, help="Redraw the figures of an existing results folder."
    )
    return parser.parse_args()


def scenes() -> dict[str, np.ndarray]:
    """Central 512 x 512 crop of the high-resolution band of every available tile pair."""
    found = {}
    for folder, name in available_tiles():
        pan = np.asarray(load_tile_pair(folder, name).pan.data, dtype=np.float64)
        if min(pan.shape) < CROP:
            continue
        top, left = (pan.shape[0] - CROP) // 2, (pan.shape[1] - CROP) // 2
        found[folder.name] = pan[top : top + CROP, left : left + CROP]
    return found


def _apply(blur: Blur, scene: np.ndarray) -> np.ndarray:
    if blur.psf is not None:
        return degrade(scene, blur.psf, boundary="wrap")
    return np.real(np.fft.ifft2(np.fft.fft2(scene) * blur.otf(scene.shape)))


def _scores(scene: np.ndarray, estimate: np.ndarray, span: float) -> dict[str, float]:
    return {
        "psnr": psnr(scene, estimate, span),
        "ssim": ssim(scene, estimate, span),
        "epi": edge_preservation_index(scene, estimate),
    }


def run_case(case: tuple) -> dict:
    """Degrade one scene with one blur and noise level, restore it every way, score it."""
    threadpool_limits(1)
    sensor, scene, blur_name, bsnr, seed = case
    blur = BLURS[blur_name]()
    span = float(np.ptp(scene))
    clean = _apply(blur, scene)
    sigma = noise_sigma_for_bsnr(clean, bsnr)
    noisy = clean + np.random.default_rng(seed).normal(0, sigma, clean.shape)

    def score(estimate):
        return _scores(scene, estimate, span)

    def best(estimates):
        """Choose by PSNR (cheap), then score the winner fully (SSIM is the costly part)."""
        ranked = [(psnr(scene, e, span), setting, e) for setting, e in estimates]
        _, setting, winner = max(ranked, key=lambda item: item[0])
        return score(winner), setting

    rows = {"degraded": (score(noisy), None)}
    rows["inverse (naive)"] = (score(inverse_filter(noisy, blur, pad=0)), None)
    rows["inverse (best threshold)"] = best(
        (t, inverse_filter(noisy, blur, threshold=t, pad=0)) for t in THRESHOLDS
    )
    rows["inverse (best radial limit)"] = best(
        (c, inverse_filter(noisy, blur, threshold=1e-3, cutoff=c, pad=0)) for c in CUTOFFS
    )
    curve, best_k = [], (-np.inf, None, None)
    for i, k in enumerate(K_VALUES):
        estimate = wiener_filter(noisy, blur, k=k, pad=0)
        point = {"k": float(k), "psnr": psnr(scene, estimate, span)}
        if i % 2 == 0:  # SSIM on every second point keeps the curve's shape at half the cost
            point["ssim"] = ssim(scene, estimate, span)
        curve.append(point)
        if point["psnr"] > best_k[0]:
            best_k = (point["psnr"], float(k), estimate)
    rows["Wiener (best constant K)"] = (score(best_k[2]), best_k[1])
    rows["Wiener (automatic)"] = (score(wiener_filter(noisy, blur, pad=0)), None)
    oracle = np.abs(np.fft.fft2(scene)) ** 2 / scene.size
    rows["Wiener (true spectrum)"] = (
        score(wiener_filter(noisy, blur, signal_spectrum=oracle, noise_sigma=sigma, pad=0)),
        None,
    )
    cls = constrained_least_squares(noisy, blur, pad=0)
    rows["CLS (automatic)"] = (score(cls.image), cls.gamma)
    return {
        "case": {"sensor": sensor, "blur": blur_name, "bsnr": bsnr, "seed": seed},
        "noise_sigma": sigma,
        "methods": {name: {**s, "setting": setting} for name, (s, setting) in rows.items()},
        "k_curve": curve,
    }


def main() -> None:
    args = parse_args()
    if args.plot_only:
        plot(args.plot_only)
        return
    found = scenes()
    cases = [
        (sensor, scene, blur, bsnr, seed)
        for sensor, scene in found.items()
        for blur in BLURS
        for bsnr in args.bsnr
        for seed in range(args.seeds)
    ]
    print(f"{len(cases)} cases ({len(found)} scenes) on {args.workers} processes", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = []
        for done, result in enumerate(pool.map(run_case, cases, chunksize=1), start=1):
            results.append(result)
            if done % max(1, len(cases) // 10) == 0:
                print(f"  {done}/{len(cases)} in {time.perf_counter() - start:.0f} s", flush=True)
    folder = args.out / f"{datetime.now():%Y%m%d_%H%M%S}_restoration_study"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "cases.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["sensor", "blur", "bsnr", "seed", "method", "psnr", "ssim", "epi", "setting"]
        )
        for r in results:
            c = r["case"]
            for method, m in r["methods"].items():
                writer.writerow(
                    [
                        c["sensor"],
                        c["blur"],
                        c["bsnr"],
                        c["seed"],
                        method,
                        f"{m['psnr']:.4f}",
                        f"{m['ssim']:.5f}",
                        f"{m['epi']:.5f}",
                        m["setting"],
                    ]
                )
    with (folder / "k_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sensor", "blur", "bsnr", "seed", "k", "psnr", "ssim"])
        for r in results:
            c = r["case"]
            for point in r["k_curve"]:
                writer.writerow(
                    [
                        c["sensor"],
                        c["blur"],
                        c["bsnr"],
                        c["seed"],
                        f"{point['k']:.3e}",
                        f"{point['psnr']:.4f}",
                        f"{point['ssim']:.5f}" if "ssim" in point else "",
                    ]
                )
    summary: dict = {}
    for r in results:
        c = r["case"]
        key = f"{c['blur']} | BSNR {c['bsnr']:.0f}"
        for method, m in r["methods"].items():
            summary.setdefault(key, {}).setdefault(method, []).append(m["psnr"])
    summary = {
        key: {method: round(float(np.median(v)), 2) for method, v in methods.items()}
        for key, methods in summary.items()
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(folder)
    print(f"done in {time.perf_counter() - start:.0f} s; results in {folder}", flush=True)


# Figures. Categorical slots (fixed order) and a single-hue ramp for the ordered noise levels.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
RAMP = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]  # BSNR 50 (light) to 20 (dark)
SHOWN = [
    "degraded",
    "inverse (best threshold)",
    "Wiener (best constant K)",
    "Wiener (automatic)",
    "Wiener (true spectrum)",
    "CLS (automatic)",
]


def _median(rows, key, **match) -> float:
    values = [float(r[key]) for r in rows if all(r[k] == v for k, v in match.items()) and r[key]]
    return float(np.median(values)) if values else float("nan")


def plot(folder: Path) -> None:
    """Draw the study's figures from its CSV files."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    cases = list(csv.DictReader((folder / "cases.csv").open(encoding="utf-8")))
    curves = list(csv.DictReader((folder / "k_curves.csv").open(encoding="utf-8")))
    blurs = list(dict.fromkeys(r["blur"] for r in cases))
    levels = sorted({r["bsnr"] for r in cases}, key=float, reverse=True)

    fig, axes = plt.subplots(1, len(blurs), figsize=(11, 3.6), layout="constrained")
    ks = sorted({r["k"] for r in curves}, key=float)
    for ax, blur in zip(axes, blurs, strict=True):
        lines = []
        for colour, level in zip(RAMP, levels, strict=False):
            y = [_median(curves, "psnr", blur=blur, bsnr=level, k=k) for k in ks]
            lines += ax.plot([float(k) for k in ks], y, color=colour, lw=1.6)
        ax.set_xscale("log")
        ax.set_title(blur, fontsize=9)
        ax.set_xlabel("constant K")
        ax.grid(alpha=0.25, lw=0.5)
        # Names beside the left ends, where the curves are far apart (BSNR 50 on top).
        label_line_ends(ax, lines, [f"BSNR {float(v):.0f}" for v in levels], side="left")
        ax.set_xticks([1e-6, 1e-4, 1e-2, 1.0])  # ticks only where there is data
        ax.minorticks_off()
    axes[0].set_ylabel("PSNR (dB), median of 12 cases")
    fig.suptitle("Wiener filter with a constant K: PSNR against K, one curve per BSNR", fontsize=10)
    _save_clean(fig, folder / "psnr_vs_k.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(blurs), figsize=(11, 3.9), layout="constrained", sharey=False)
    x = [float(level) for level in levels]
    for ax, blur in zip(axes, blurs, strict=True):
        for colour, method in zip(SERIES, SHOWN, strict=True):
            y = [_median(cases, "psnr", blur=blur, bsnr=level, method=method) for level in levels]
            style = "--" if method == "degraded" else "-"
            ax.plot(x, y, style, color=colour, lw=1.8, marker="o", ms=4, label=method)
        ax.set_title(blur, fontsize=9)
        ax.set_xlabel("BSNR (dB)")
        ax.invert_xaxis()  # noisier to the right
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("PSNR (dB), median of 12 cases")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, names, loc="outside lower center", ncol=len(SHOWN), frameon=False, fontsize=8
    )  # below the panels: clear of every curve
    fig.suptitle(
        "Restoration quality against noise (naive inverse not shown: -40 to +60 dB)", fontsize=10
    )
    _save_clean(fig, folder / "methods_vs_noise.png")
    plt.close(fig)

    _visual_example(folder, plt)


def _save_clean(fig, path: Path) -> None:
    """Save ``fig`` only if no label or legend touches a curve or another label."""
    problems = label_collisions(fig)
    if problems:
        raise RuntimeError(f"{path.name}: labels collide: " + "; ".join(problems))
    fig.savefig(path, dpi=150)


def _visual_example(folder: Path, plt) -> None:
    """Motion blur at BSNR 30 on the SPOT 6 crop: the scene and five restorations."""
    found = scenes()
    sensor = "spot6_7" if "spot6_7" in found else next(iter(found))
    scene = found[sensor]
    blur = BLURS["motion 9 px at 30 deg"]()
    clean = _apply(blur, scene)
    sigma = noise_sigma_for_bsnr(clean, 30.0)
    noisy = clean + np.random.default_rng(0).normal(0, sigma, clean.shape)
    span = float(np.ptp(scene))
    best_t = max(
        THRESHOLDS, key=lambda t: psnr(scene, inverse_filter(noisy, blur, threshold=t, pad=0), span)
    )
    panels = [
        ("scene", scene),
        ("blurred + noise", noisy),
        ("naive inverse", inverse_filter(noisy, blur, pad=0)),
        (f"inverse, threshold {best_t:.2g}", inverse_filter(noisy, blur, threshold=best_t, pad=0)),
        ("Wiener, automatic", wiener_filter(noisy, blur, pad=0)),
        ("CLS, automatic", constrained_least_squares(noisy, blur, pad=0).image),
    ]
    low, high = np.percentile(scene, [2, 98])
    crop = (slice(128, 384), slice(128, 384))
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 2.6), layout="constrained")
    for ax, (title, image) in zip(axes, panels, strict=True):
        ax.imshow(
            np.clip((image[crop] - low) / (high - low), 0, 1), cmap="gray", interpolation="nearest"
        )
        score = "" if title == "scene" else f"\n{psnr(scene, image, span):.1f} dB"
        ax.set_title(title + score, fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Motion blur (9 px at 30 deg), BSNR 30 dB, {sensor} crop 256 x 256", fontsize=10)
    _save_clean(fig, folder / "visual_example.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
