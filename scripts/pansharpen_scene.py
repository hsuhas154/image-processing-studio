r"""Pan-sharpen a whole delivered scene into a GeoTIFF of reflectances.

The scene is processed in blocks within the project's memory policy
(``configs/processing.yaml``). Reflectances are stored as 16-bit integers, multiplied by 10000,
with 0 for missing data; the run's settings go into a JSON file beside the image.

The sensor is recognised from the product's files. Examples::

    python scripts/pansharpen_scene.py --product-dir data/raw/<product>

    python scripts/pansharpen_scene.py --product-dir data/raw/spot6_la_crau_2024

    python scripts/pansharpen_scene.py --product-dir data/raw/landsat8_la_crau_2024 \
        --method "Gram-Schmidt, adaptive"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ipstudio.core.paths import CONFIG_DIR, PROCESSED_DIR
from ipstudio.fusion.pansharpening import METHODS
from ipstudio.fusion.resolution import nyquist_gain
from ipstudio.fusion.scenes import sharpen_scene
from ipstudio.io.overview import detect_sensor
from ipstudio.io.sensors import load_sensors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sensor",
        help="Sensor key in configs/sensors.yaml (default: recognised from the product's files).",
    )
    parser.add_argument("--product-dir", required=True, type=Path, help="Product root folder.")
    parser.add_argument(
        "--method",
        choices=list(METHODS),
        default="MTF filter, regression",
        metavar="METHOD",
        help=f"One of {', '.join(map(repr, METHODS))} (default: %(default)r).",
    )
    parser.add_argument(
        "--strength", type=float, default=1.0, help="Scales the injected detail (default: 1)."
    )
    parser.add_argument("--sigma", type=float, help="PAN to MS blur, PAN px (default: measured).")
    parser.add_argument(
        "--out",
        type=Path,
        help="Output GeoTIFF (default: data/processed/pansharpened/<product>_<method>.tif).",
    )
    args = parser.parse_args()

    sensors = load_sensors(CONFIG_DIR / "sensors.yaml")
    args.sensor = args.sensor or detect_sensor(args.product_dir, sensors)
    if args.sensor is None:
        raise SystemExit(f"No sensor definition matches {args.product_dir}.")
    spec = sensors[args.sensor]
    stem = args.method.lower().replace(", ", "_").replace(" + ", "_").replace(" ", "_")
    out = args.out or PROCESSED_DIR / "pansharpened" / f"{args.product_dir.name}_{stem}.tif"
    start = time.perf_counter()

    def started(source, plan) -> None:
        sigma, ratio = source.geometry.sigma, source.geometry.ratio
        print(f"PAN to MS blur {sigma:.2f} px (MTF {nyquist_gain(sigma, ratio):.3f} at MS Nyquist)")
        height, width = source.shape
        print(f"{height} x {width} pixels, {len(source.band_names)} bands: {plan.summary}")

    began = None

    def progress(done: int, total: int) -> None:
        nonlocal began
        began = began or time.perf_counter()
        if done % max(1, total // 8) == 0 or done == total:
            spent = time.perf_counter() - began
            left = spent / done * (total - done)
            print(f"  {done}/{total} blocks, {spent:.0f} s, about {left:.0f} s left", flush=True)

    record = {"sensor": args.sensor, "product": args.product_dir.name}
    record |= sharpen_scene(
        args.product_dir,
        spec,
        out,
        method=args.method,
        strength=args.strength,
        sigma=args.sigma,
        started=started,
        progress=progress,
    )
    record["seconds"] = round(time.perf_counter() - start, 1)
    out.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"wrote {out} in {record['seconds']:.0f} s")


if __name__ == "__main__":
    main()
