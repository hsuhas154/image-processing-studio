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

Results go to ``experiments/results/<timestamp>_features_<study>/`` (CSV and figures).

Example::

    python scripts/features_study.py edges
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

from ipstudio.features.edges import canny
from ipstudio.io.samples import available_tiles, load_tile_pair
from ipstudio.io.tiling import TilePair
from ipstudio.visualization.plots import label_collisions

REPO_ROOT = Path(__file__).resolve().parents[1]
EDGE_SETTINGS = {"sigma": 1.0, "low": 0.7, "high": 0.9}
TRUE_COLOUR = ("red", "green", "blue")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study", choices=["edges"])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "results")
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


def main() -> None:
    args = parse_args()
    out = args.out / f"{datetime.now():%Y%m%d_%H%M%S}_features_{args.study}"
    if args.study == "edges":
        edge_study(out)


if __name__ == "__main__":
    main()
