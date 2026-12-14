r"""Pan-sharpen a whole delivered scene into a GeoTIFF of reflectances.

The scene is processed in blocks within the project's memory policy
(``configs/processing.yaml``). Reflectances are stored as 16-bit integers, multiplied by 10000,
with 0 for missing data; the run's settings go into a JSON file beside the image.

Examples::

    python scripts/pansharpen_scene.py --sensor spot6_7 --product-dir data/raw/spot6_la_crau_2024

    python scripts/pansharpen_scene.py --sensor landsat8_9_oli \
        --product-dir data/raw/landsat8_la_crau_2024 --method "Gram-Schmidt, adaptive"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ipstudio.core.execution import execute
from ipstudio.core.paths import CONFIG_DIR, PROCESSED_DIR
from ipstudio.core.planning import load_memory_policy, plan_execution
from ipstudio.fusion.pansharpening import METHODS
from ipstudio.fusion.resolution import nyquist_gain
from ipstudio.fusion.scenes import (
    REFLECTANCE_SCALE,
    PanMsSource,
    measure_blur,
    sample_statistics,
    sharpening_operation,
)
from ipstudio.io.block_io import GeoTiffSink
from ipstudio.io.sensors import load_sensors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sensor", required=True, help="Sensor key in configs/sensors.yaml.")
    parser.add_argument("--product-dir", required=True, type=Path, help="Product root folder.")
    parser.add_argument("--method", choices=list(METHODS), default="MTF filter, regression")
    parser.add_argument("--strength", type=float, default=1.0, help="Scales the injected detail.")
    parser.add_argument("--sigma", type=float, help="PAN to MS blur, PAN px (default: measured).")
    parser.add_argument("--out", type=Path, help="Output GeoTIFF.")
    args = parser.parse_args()

    spec = load_sensors(CONFIG_DIR / "sensors.yaml")[args.sensor]
    stem = args.method.lower().replace(", ", "_").replace(" + ", "_").replace(" ", "_")
    out = args.out or PROCESSED_DIR / "pansharpened" / f"{args.product_dir.name}_{stem}.tif"
    start = time.perf_counter()
    with PanMsSource.open(args.product_dir, spec) as source:
        sigma = args.sigma or measure_blur(source)
        source.set_blur(sigma)
        ratio = source.geometry.ratio
        print(f"PAN to MS blur {sigma:.2f} px (MTF {nyquist_gain(sigma, ratio):.3f} at MS Nyquist)")
        statistics = sample_statistics(source)
        operation = sharpening_operation(
            args.method, statistics, ratio, strength=args.strength, scale=REFLECTANCE_SCALE
        )
        channels = source.n_bands
        # Reading a block also holds the PAN, the MS pixels and the resampling's copies.
        plan = plan_execution(
            source.shape,
            channels,
            operation,
            load_memory_policy(),
            read_bytes_per_pixel=8.0 * 3 * channels,
        )
        height, width = source.shape
        bands = len(source.band_names)
        print(f"{height} x {width} pixels, {bands} bands: {plan.summary}")
        began = time.perf_counter()

        def progress(done: int, total: int) -> None:
            if done % max(1, total // 8) == 0 or done == total:
                spent = time.perf_counter() - began
                left = spent / done * (total - done)
                print(
                    f"  {done}/{total} blocks, {spent:.0f} s, about {left:.0f} s left", flush=True
                )

        with GeoTiffSink(
            out,
            height,
            width,
            bands,
            "uint16",
            transform=source.transform,
            crs=source.crs,
            nodata=source.nodata,
            band_names=source.band_names,
        ) as sink:
            execute(source, operation, sink, plan, nodata=source.nodata, progress=progress)
    record = {
        "sensor": args.sensor,
        "product": args.product_dir.name,
        "method": args.method,
        "strength": args.strength,
        "blur_pan_px": round(sigma, 4),
        "grid_offset_pan_px": list(source.geometry.offset),
        "bands": list(source.band_names),
        "reflectance_scale": REFLECTANCE_SCALE,
        "plan": plan.as_dict(),
        "seconds": round(time.perf_counter() - start, 1),
    }
    out.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"wrote {out} in {record['seconds']:.0f} s")


if __name__ == "__main__":
    main()
