r"""Measure a coarse sensor's MTF at Nyquist against SPOT 6 PAN (reference-image method).

The SPOT 6 PAN (1.5 m) is sharp at the coarse sensors' frequencies. In each window inside its
footprint, the given coarse bands are mixed to resemble the SPOT PAN spectrally (weights fitted
on heavily smoothed images, ``restoration.reference_mtf.spectral_weights``), and the mixture is
fitted as the SPOT PAN blurred by a Gaussian and shifted (``fit_reference_mtf``). The median over
the windows is reported with its interquartile range; failed fits (width at the search limit,
correlation below 0.95: clouds, changed fields) are discarded.

Windows are independent, so they run in parallel processes (one per physical core by default),
each limited to one linear-algebra thread: many small solves spread over all threads in one
process mostly wait on each other.

Examples::

    python scripts/measure_mtf.py --sensor sentinel2_l1c \
        --product-dir data/raw/sentinel2_l1c_la_crau_2024 --bands blue green red nir

    python scripts/measure_mtf.py --sensor landsat8_9_oli \
        --product-dir data/raw/landsat8_la_crau_2024 --bands pan
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from threadpoolctl import threadpool_limits

from ipstudio.io.raster_io import open_raster
from ipstudio.io.sensors import BandFile, SensorSpec, find_band_file, load_sensors
from ipstudio.restoration.degradation import gaussian_sigma_for_mtf
from ipstudio.restoration.reference_mtf import Grid, fit_reference_mtf, spectral_weights

REPO_ROOT = Path(__file__).resolve().parents[1]
#: SPOT 6 PAN products are restored to an MTF of 0.39 at the 2 m detector Nyquist (user guide).
SPOT_RESTORED_GAIN, SPOT_DETECTOR_M = 0.39, 2.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sensor", required=True, help="Coarse sensor key in sensors.yaml.")
    parser.add_argument(
        "--product-dir", required=True, type=Path, help="Coarse product inside the SPOT 6 scene."
    )
    parser.add_argument("--bands", nargs="+", required=True, help="Band names ('pan' for PAN).")
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "spot6_la_crau_2024",
        help="SPOT 6 product used as the sharp reference (default: data/raw/spot6_la_crau_2024).",
    )
    parser.add_argument(
        "--window-m", type=float, default=2000.0, help="Window side in metres (default: 2000)."
    )
    parser.add_argument("--windows", type=int, default=16, help="Number of windows (default: 16).")
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() // 2,
        help="Parallel processes (default: %(default)s).",
    )
    parser.add_argument(
        "--sensors",
        type=Path,
        default=REPO_ROOT / "configs" / "sensors.yaml",
        help="Sensor definitions (default: configs/sensors.yaml).",
    )
    return parser.parse_args()


def band_file(sensor: SensorSpec, band: str) -> BandFile:
    """Return the file holding ``band`` (PAN, a synthesis band or an MS band) of a product."""
    for candidate in [*sensor.high_res_files, *sensor.ms]:
        if candidate.bands == [band]:
            return candidate
    raise SystemExit(f"Band {band!r} is not a single-band file of this sensor.")


def window_centres(pan: rasterio.DatasetReader, side: float, count: int) -> list[tuple]:
    """Centres of a regular grid of windows inside the reference footprint, with a margin."""
    left, bottom, right, top = pan.bounds
    margin = side / 2 + 300.0
    per_axis = int(np.ceil(np.sqrt(count)))
    xs = np.linspace(left + margin, right - margin, per_axis)
    ys = np.linspace(top - margin, bottom + margin, per_axis)
    return [(x, y) for y in ys for x in xs][:count]


def reference_window(pan, x0: float, y0: float, side: float) -> tuple[np.ndarray, Grid]:
    """SPOT PAN window with top-left corner ``(x0, y0)`` (metres) and its grid."""
    pan_grid = Grid.from_affine(pan.transform)
    col = int((x0 - pan_grid.x0) / pan_grid.pixel)
    row = int((pan_grid.y0 - y0) / pan_grid.pixel)
    size = int(side / pan_grid.pixel)
    data = pan.read(1, window=Window(col, row, size, size)).astype(np.float64)
    if (data == 0).mean() > 0.001:
        raise ValueError("reference window has nodata")
    grid = Grid(pan_grid.x0 + col * pan_grid.pixel, pan_grid.y0 - row * pan_grid.pixel, 1.5)
    return data, grid


def _one_thread() -> None:
    threadpool_limits(1)  # one linear-algebra thread per worker process


def fit_window(job: tuple) -> object | None:
    """Fit one window (runs in a worker process); ``None`` when the window is unusable."""
    sensors_path, sensor_name, product_dir, bands, reference_dir, side, cx, cy = job
    sensor = load_sensors(sensors_path)[sensor_name]
    pan_path = next(reference_dir.glob("**/IMG_SPOT6_P_*_R1C1.JP2"))
    stack = []
    for band in bands:
        with open_raster(find_band_file(product_dir, band_file(sensor, band))) as src:
            grid = Grid.from_affine(src.transform)
            n = int(side / grid.pixel)
            col = int((cx - side / 2 - grid.x0) / grid.pixel)
            row = int((grid.y0 - (cy + side / 2)) / grid.pixel)
            stack.append(src.read(1, window=Window(col, row, n, n)).astype(np.float64))
    coarse = np.stack(stack, axis=2)
    if (coarse == 0).mean() > 0.001:
        return None
    sub = Grid(grid.x0 + col * grid.pixel, grid.y0 - row * grid.pixel, grid.pixel)
    margin = 4.5 * grid.pixel + 60.0
    with open_raster(pan_path) as pan:
        try:
            fine, fine_grid = reference_window(
                pan, sub.x0 - margin, sub.y0 + margin, n * grid.pixel + 2 * margin
            )
        except ValueError:
            return None
    weights = spectral_weights(fine, fine_grid, coarse, sub)
    target = coarse @ weights
    reference_sigma = gaussian_sigma_for_mtf(SPOT_RESTORED_GAIN, SPOT_DETECTOR_M)
    fit = fit_reference_mtf(fine, fine_grid, target, sub, reference_sigma_m=reference_sigma)
    return None if fit.at_bound or fit.correlation < 0.95 else (fit, weights)


def main() -> None:
    args = parse_args()
    with open_raster(next(args.reference_dir.glob("**/IMG_SPOT6_P_*_R1C1.JP2"))) as pan:
        centres = window_centres(pan, args.window_m, args.windows)
    bands = tuple(args.bands)
    jobs = [
        (
            args.sensors,
            args.sensor,
            args.product_dir,
            bands,
            args.reference_dir,
            args.window_m,
            x,
            y,
        )
        for x, y in centres
    ]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_one_thread) as pool:
        outcomes = [o for o in pool.map(fit_window, jobs) if o is not None]
    elapsed = time.perf_counter() - start
    label = f"{args.sensor} {'+'.join(bands)}"
    if not outcomes:
        print(f"{label}: no usable window")
        return
    fits = [fit for fit, _ in outcomes]
    gains = np.array([f.nyquist_gain for f in fits])
    q1, median, q3 = np.percentile(gains, [25, 50, 75])
    weights = np.median([w for _, w in outcomes], axis=0)
    shift = np.median([f.shift_m for f in fits], axis=0)
    print(
        f"{label}: MTF at Nyquist {median:.3f} (IQR {q1:.3f} to {q3:.3f}, {len(fits)} of "
        f"{len(centres)} windows of {args.window_m:.0f} m); correlation "
        f"{np.median([f.correlation for f in fits]):.4f}; band weights {np.round(weights, 2)}; "
        f"shift to SPOT ({shift[0]:+.1f}, {shift[1]:+.1f}) m; {elapsed:.0f} s on "
        f"{args.workers} processes",
        flush=True,
    )


if __name__ == "__main__":
    main()
