r"""Feature studies on every sensor's tiles and every component (PAN, MS bands, true colour).

``edges``: do the edges of each MS band, of the true-colour composite and of all MS bands
together agree with the PAN's? For each sensor, every component is compared with the PAN
reduced to the component's own grid (block means over the resolution ratio): Canny with the same
settings on both (sigma 1, quantile thresholds 0.7 and 0.9), and the F1 score of the two edge
maps with a one-pixel tolerance (precision: share of the component's edges within one pixel of
a PAN edge; recall: the reverse). The true-colour composite is computed both with Di Zenzo's
multi-band gradient and as the plain mean of red, green and blue, to show what averaging loses.
Sentinel-2's 10 m bands (blue, green, red, NIR) share the synthetic PAN's grid; its 20 m bands
are compared with the PAN reduced to 20 m.

``corners``: are the corners of each component the PAN's corners? For each sensor and
component, the 100 and the 300 strongest Harris (and Shi-Tomasi) corners at least 3 pixels apart,
ranked by strength alone, are compared with the PAN's on the same grid; repeatability is the
share of corners with a counterpart within 1.5 pixels, averaged over both directions.

``hog``: how similar is each component's local shape description to the PAN's? HOG (8 px
cells, 3 x 3 blocks, 9 orientations) of the component and of the PAN on the same grid; the
score is the mean cosine similarity of corresponding blocks (1: identical gradient layouts).

``sift``: can a component's SIFT keypoints be matched to the PAN's? SIFT on the component and
on the PAN on the same grid, descriptors matched (ratio 0.8, mutual), then a translation fitted
by RANSAC (1 px tolerance): matches, inlier share and the fitted shift (near zero for the same
acquisition; any residual is PAN/MS misregistration).

Results go to ``experiments/results/<timestamp>_features_<study>/`` (CSV and figures).

Example::

    python scripts/features_study.py edges
    python scripts/features_study.py corners
    python scripts/features_study.py hog
    python scripts/features_study.py sift
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from ipstudio.features.corners import harris, shi_tomasi
from ipstudio.features.edges import canny
from ipstudio.features.hog import hog
from ipstudio.features.matching import match_descriptors, ransac
from ipstudio.features.sift import sift
from ipstudio.io.samples import available_tiles, load_tile_pair
from ipstudio.io.tiling import TilePair
from ipstudio.visualization.plots import label_collisions

REPO_ROOT = Path(__file__).resolve().parents[1]
EDGE_SETTINGS = {"sigma": 1.0, "low": 0.7, "high": 0.9}
TRUE_COLOUR = ("red", "green", "blue")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study", choices=["edges", "corners", "hog", "sift"], help="Study to run.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "experiments" / "results",
        help="Results folder (default: experiments/results).",
    )
    return parser.parse_args()


def reduce(image: np.ndarray, factor: int) -> np.ndarray:
    """Block means over ``factor x factor`` pixels (a band seen at a coarser resolution)."""
    if factor == 1:
        return image
    height, width = (s - s % factor for s in image.shape[:2])
    trimmed = image[:height, :width]
    return trimmed.reshape(height // factor, factor, width // factor, factor).mean(axis=(1, 3))


def edge_agreement(candidate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Precision, recall and F1 of two edge maps with a one-pixel tolerance."""
    near = np.ones((3, 3), dtype=bool)
    precision = (candidate & ndi.binary_dilation(reference, near)).sum() / max(candidate.sum(), 1)
    recall = (reference & ndi.binary_dilation(candidate, near)).sum() / max(reference.sum(), 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def components(pair: TilePair) -> list[tuple[str, np.ndarray, int]]:
    """``(name, image, factor)``: each component and its pixel size in PAN pixels."""
    ms = np.asarray(pair.ms.data, dtype=np.float64)
    names = list(pair.ms.band_names)
    found = [(f"MS {name}", ms[:, :, k], pair.ratio) for k, name in enumerate(names)]
    if set(TRUE_COLOUR) <= set(names):
        rgb = ms[:, :, [names.index(b) for b in TRUE_COLOUR]]
        found.append(("true colour (Di Zenzo)", rgb, pair.ratio))
        found.append(("true colour (mean of R, G, B)", rgb.mean(axis=2), pair.ratio))
    found.append(("all MS bands (Di Zenzo)", ms, pair.ratio))
    if pair.hr_bands is not None:  # Sentinel-2: 10 m bands on the synthetic PAN's grid
        hr = np.asarray(pair.hr_bands.data, dtype=np.float64)
        hr_names = list(pair.hr_bands.band_names)
        found += [(f"10 m {name}", hr[:, :, k], 1) for k, name in enumerate(hr_names)]
        rgb = hr[:, :, [hr_names.index(b) for b in TRUE_COLOUR]]
        found.append(("10 m true colour (Di Zenzo)", rgb, 1))
        found.append(("10 m true colour (mean of R, G, B)", rgb.mean(axis=2), 1))
    return found


def edge_study(out: Path) -> None:
    rows, examples = [], {}
    for folder, name in available_tiles():
        pair = load_tile_pair(folder, name)
        pan = np.asarray(pair.pan.data, dtype=np.float64)
        references = {}
        for component, image, factor in components(pair):
            if factor not in references:
                references[factor] = canny(reduce(pan, factor), **EDGE_SETTINGS)
            reference = references[factor]
            edges = canny(image, **EDGE_SETTINGS)
            h, w = min(edges.shape[0], reference.shape[0]), min(edges.shape[1], reference.shape[1])
            scores = edge_agreement(edges[:h, :w], reference[:h, :w])
            rows.append({"sensor": folder.name, "component": component, "grid_m": factor, **scores})
            examples[(folder.name, component)] = (edges, reference)
        print(folder.name, "done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "edges.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{'sensor':16s} {'component':36s} {'precision':>9s} {'recall':>7s} {'F1':>6s}")
    for r in rows:
        print(
            f"{r['sensor']:16s} {r['component']:36s} {r['precision']:9.3f} {r['recall']:7.3f} "
            f"{r['f1']:6.3f}"
        )
    _edge_figure(examples, out)
    print(f"\nresults in {out}")


def _overlay(edges: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """RGB map: white both, orange only the component, blue only the PAN."""
    image = np.zeros((*edges.shape, 3))
    image[edges & reference] = (1.0, 1.0, 1.0)
    image[edges & ~reference] = (0.96, 0.45, 0.19)
    image[~edges & reference] = (0.15, 0.49, 0.88)
    return image


def _edge_figure(examples, out: Path) -> None:
    sensors = list(dict.fromkeys(s for s, _ in examples))
    shown = ["true colour (Di Zenzo)", "MS nir", "all MS bands (Di Zenzo)"]
    fig, axes = plt.subplots(
        len(sensors), len(shown), figsize=(10, 3.3 * len(sensors)), layout="constrained"
    )
    for row, sensor in enumerate(sensors):
        for col, component in enumerate(shown):
            ax = axes[row, col]
            # Sentinel-2 has no MS true colour or MS NIR: use its 10 m bands instead.
            candidates = [(sensor, component), (sensor, "10 m " + component.removeprefix("MS "))]
            key = next((k for k in candidates if k in examples), None)
            ax.axis("off")
            if key is None:
                continue
            edges, reference = examples[key]
            h, w = min(edges.shape[0], reference.shape[0]), min(edges.shape[1], reference.shape[1])
            crop = (slice(0, min(h, 160)), slice(0, min(w, 160)))
            ax.imshow(_overlay(edges[:h, :w], reference[:h, :w])[crop], interpolation="nearest")
            ax.set_title(f"{sensor}: {key[1]}", fontsize=8)
    fig.suptitle(
        "Edges of a component against the PAN's on the same grid "
        "(white: both; orange: component only; blue: PAN only)",
        fontsize=10,
    )
    problems = label_collisions(fig)
    if problems:
        raise RuntimeError("; ".join(problems))
    fig.savefig(out / "edge_overlays.png", dpi=130)
    plt.close(fig)


CORNER_COUNTS = (100, 300)
DETECTORS = {"Harris": harris, "Shi-Tomasi": shi_tomasi}


def repeatability(a: np.ndarray, b: np.ndarray, tolerance: float = 1.5) -> float:
    """Share of points with a counterpart within ``tolerance`` pixels, averaged both ways."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    distance = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    forward = (distance.min(axis=1) <= tolerance).mean()
    backward = (distance.min(axis=0) <= tolerance).mean()
    return float((forward + backward) / 2)


def strongest(find, image: np.ndarray, count: int) -> np.ndarray:
    """Return the ``count`` strongest corners, ranked by strength alone.

    No relative threshold: one very strong corner (a bright roof) would otherwise suppress the
    rest, and two detectors would be compared on different numbers of corners.
    """
    return find(image, max_corners=count, threshold_rel=0.0)


def corner_study(out: Path) -> None:
    rows, examples = [], {}
    for folder, name in available_tiles():
        pair = load_tile_pair(folder, name)
        pan = np.asarray(pair.pan.data, dtype=np.float64)
        for detector, find in DETECTORS.items():
            references: dict[tuple[int, int], np.ndarray] = {}
            for component, image, factor in components(pair):
                for count in CORNER_COUNTS:
                    if (factor, count) not in references:
                        references[factor, count] = strongest(find, reduce(pan, factor), count)
                    found = strongest(find, image, count)
                    rows.append(
                        {
                            "sensor": folder.name,
                            "detector": detector,
                            "component": component,
                            "corners": count,
                            "repeatability": repeatability(found, references[factor, count]),
                        }
                    )
                    if count == CORNER_COUNTS[0]:
                        examples[(folder.name, detector, component)] = (
                            found,
                            references[factor, count],
                            reduce(pan, factor),
                        )
        print(folder.name, "done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "corners.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = {
        (r["sensor"], r["component"], r["detector"], r["corners"]): r["repeatability"] for r in rows
    }
    heads = [f"{d[:6]} {n}" for d in DETECTORS for n in CORNER_COUNTS]
    print(f"\n{'sensor':16s} {'component':36s} " + " ".join(f"{h:>11s}" for h in heads))
    for sensor, component in dict.fromkeys((r["sensor"], r["component"]) for r in rows):
        values = [table[sensor, component, d, n] for d in DETECTORS for n in CORNER_COUNTS]
        print(f"{sensor:16s} {component:36s} " + " ".join(f"{v:11.3f}" for v in values))
    _corner_figure(examples, out)
    print(f"\nresults in {out}")


def _corner_figure(examples, out: Path) -> None:
    sensors = list(dict.fromkeys(s for s, _, _ in examples))
    shown = ["true colour (Di Zenzo)", "MS nir"]
    fig, axes = plt.subplots(
        len(sensors), len(shown), figsize=(8, 3.6 * len(sensors)), layout="constrained"
    )
    handles = None
    for row, sensor in enumerate(sensors):
        for col, component in enumerate(shown):
            ax = axes[row, col]
            ax.axis("off")
            candidates = [
                (sensor, "Harris", component),
                (sensor, "Harris", "10 m " + component.removeprefix("MS ")),
            ]
            key = next((k for k in candidates if k in examples), None)
            if key is None:
                continue
            found, reference, pan = examples[key]
            side = min(128, pan.shape[0], pan.shape[1])
            low, high = np.percentile(pan[:side, :side], [2, 98])
            ax.imshow(np.clip((pan[:side, :side] - low) / (high - low), 0, 1), cmap="gray")
            r = reference[(reference[:, 0] < side) & (reference[:, 1] < side)]
            f = found[(found[:, 0] < side) & (found[:, 1] < side)]
            (a,) = ax.plot(
                r[:, 1],
                r[:, 0],
                "o",
                ms=7,
                mfc="none",
                mec="#257de0",
                mew=1.4,
                ls="none",
                label="PAN corners",
            )
            (b,) = ax.plot(
                f[:, 1],
                f[:, 0],
                "+",
                ms=7,
                color="#f47230",
                mew=1.4,
                ls="none",
                label="component corners",
            )
            handles = [a, b]
            ax.set_title(f"{sensor}: {key[2]}", fontsize=8)
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(
        "The 100 strongest Harris corners of a component and of the PAN on the same grid",
        fontsize=10,
    )
    problems = label_collisions(fig)
    if problems:
        raise RuntimeError("; ".join(problems))
    fig.savefig(out / "corner_overlays.png", dpi=130)
    plt.close(fig)


def hog_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Mean cosine similarity of corresponding HOG blocks of two images on one grid."""
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    blocks_a = hog(a[:h, :w], feature_vector=False)
    blocks_b = hog(b[:h, :w], feature_vector=False)
    va = blocks_a.reshape(blocks_a.shape[0] * blocks_a.shape[1], -1)
    vb = blocks_b.reshape(blocks_b.shape[0] * blocks_b.shape[1], -1)
    cosine = (va * vb).sum(axis=1) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1))
    return float(np.mean(cosine))


def hog_study(out: Path) -> None:
    rows = []
    for folder, name in available_tiles():
        pair = load_tile_pair(folder, name)
        pan = np.asarray(pair.pan.data, dtype=np.float64)
        for component, image, factor in components(pair):
            score = hog_similarity(image, reduce(pan, factor))
            rows.append({"sensor": folder.name, "component": component, "similarity": score})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "hog.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'sensor':16s} {'component':36s} {'HOG similarity':>14s}")
    for r in rows:
        print(f"{r['sensor']:16s} {r['component']:36s} {r['similarity']:14.3f}")
    print(f"\nresults in {out}")


def sift_study(out: Path) -> None:
    rows = []
    for folder, name in available_tiles():
        pair = load_tile_pair(folder, name)
        pan = np.asarray(pair.pan.data, dtype=np.float64)
        references = {}
        for component, image, factor in components(pair):
            if factor not in references:
                references[factor] = sift(reduce(pan, factor))
            reference, found = references[factor], sift(image)
            ia, ib = match_descriptors(found.descriptors, reference.descriptors)
            row = {
                "sensor": folder.name,
                "component": component,
                "keypoints": len(found),
                "pan_keypoints": len(reference),
                "matches": len(ia),
                "inliers": 0,
                "inlier_share": 0.0,
                "shift_x": np.nan,
                "shift_y": np.nan,
            }
            if len(ia) >= 3:
                fit = ransac(found.xy[ia], reference.xy[ib], "translation", threshold=1.0)
                row.update(
                    inliers=fit.count,
                    inlier_share=fit.count / len(ia),
                    shift_x=float(fit.matrix[0, 2]),
                    shift_y=float(fit.matrix[1, 2]),
                )
            rows.append(row)
        print(folder.name, "done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sift.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"\n{'sensor':16s} {'component':36s} {'kp':>5s} {'matches':>7s} {'inliers':>7s} "
        f"{'share':>6s} {'shift x, y (px)':>16s}"
    )
    for r in rows:
        print(
            f"{r['sensor']:16s} {r['component']:36s} {r['keypoints']:5d} {r['matches']:7d} "
            f"{r['inliers']:7d} {r['inlier_share']:6.2f} {r['shift_x']:+7.2f} {r['shift_y']:+7.2f}"
        )
    print(f"\nresults in {out}")


def main() -> None:
    args = parse_args()
    out = args.out / f"{datetime.now():%Y%m%d_%H%M%S}_features_{args.study}"
    studies = {"edges": edge_study, "corners": corner_study, "hog": hog_study, "sift": sift_study}
    studies[args.study](out)


if __name__ == "__main__":
    main()
