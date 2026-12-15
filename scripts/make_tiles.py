r"""Cut co-located PAN/MS tile pairs from a delivered satellite product.

Examples
--------
Scene-centre tile of any product; the sensor is recognised from its files::

    python scripts/make_tiles.py --product-dir data/raw/<product>

The SPOT 6 product (256 x 256 MS pixels, 1024 x 1024 PAN pixels)::

    python scripts/make_tiles.py --product-dir data/raw/spot6_la_crau_2024

Five random tiles with a fixed seed::

    python scripts/make_tiles.py --product-dir data/raw/landsat8_la_crau_2024 --random 5 --seed 7

Tiles are written to ``data/processed/<sensor>/`` as ``<name>_pan.tif``, ``<name>_ms.tif``
(uint16 GeoTIFF) and ``<name>.json`` (windows, band names, grid alignment).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ipstudio.core.logging_setup import configure_logging, get_logger, log_event
from ipstudio.io.overview import detect_sensor
from ipstudio.io.raster_io import describe_raster
from ipstudio.io.sensors import find_band_file, load_sensors
from ipstudio.io.tiling import center_window, random_windows, read_tile_pair, save_tile_pair

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sensor",
        help="Sensor key in configs/sensors.yaml (default: recognised from the product's files).",
    )
    parser.add_argument("--product-dir", required=True, type=Path, help="Product root folder.")
    parser.add_argument(
        "--size", type=int, default=256, help="MS tile side in pixels (default: 256)."
    )
    parser.add_argument(
        "--center",
        nargs=2,
        type=int,
        action="append",
        metavar=("ROW", "COL"),
        help="MS pixel at the tile centre (repeatable). Defaults to the scene centre.",
    )
    parser.add_argument(
        "--random", type=int, default=0, help="Number of random tiles, instead of --center."
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for --random (default: 0).")
    parser.add_argument(
        "--max-nodata",
        type=float,
        default=0.0,
        help="Skip tiles with a larger share of empty MS pixels (default: 0).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "data" / "processed",
        help="Output folder; tiles go to <out>/<sensor> (default: data/processed).",
    )
    parser.add_argument(
        "--sensors",
        type=Path,
        default=REPO_ROOT / "configs" / "sensors.yaml",
        help="Sensor definitions (default: configs/sensors.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging("INFO")
    logger = get_logger("scripts.make_tiles")

    sensors = load_sensors(args.sensors)
    args.sensor = args.sensor or detect_sensor(args.product_dir, sensors)
    if args.sensor is None:
        raise SystemExit(f"No sensor definition matches {args.product_dir}.")
    sensor = sensors[args.sensor]
    ms_info = describe_raster(find_band_file(args.product_dir, sensor.ms[0]))
    if args.random:
        margin = args.size // 2
        windows = random_windows(
            ms_info.height, ms_info.width, args.size, args.random, args.seed, margin
        )
    elif args.center:
        half = args.size // 2
        windows = [(row - half, col - half, args.size, args.size) for row, col in args.center]
    else:
        windows = [center_window(ms_info.height, ms_info.width, args.size)]

    out_dir = args.out / args.sensor
    for window in windows:
        pair = read_tile_pair(args.product_dir, args.sensor, sensor, window)
        name = f"{args.sensor}_r{window[0]}_c{window[1]}_s{args.size}"
        if pair.nodata_fraction > args.max_nodata:
            log_event(logger, "skipped tile", tile=name, nodata_fraction=pair.nodata_fraction)
            continue
        paths = save_tile_pair(pair, out_dir, name)
        log_event(
            logger,
            "wrote tile pair",
            tile=name,
            pan_shape=pair.pan.data.shape,
            ms_shape=pair.ms.data.shape,
            ms_center_offset_pan_px=pair.ms_center_offset_pan_px,
            folder=paths["meta"].parent,
        )


if __name__ == "__main__":
    main()
