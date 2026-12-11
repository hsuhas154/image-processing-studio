r"""Co-registration study: PAN against MS within each product, and every sensor against SPOT 6.

``pan-ms``: in each tile pair, the PAN is carried onto the MS grid by both georeferencings
(``features.registration.resample_to_grid``) and compared with each MS band, the true-colour
mean and the mean of all MS bands (each scaled by its spread). What remains is the product's
band-to-band misregistration: MS content position minus PAN content position, in MS pixels
and metres, by phase correlation (iteratively refined) and by SIFT + RANSAC.

``cross-sensor``: windows of the raw Sentinel-2 L1C (synthetic PAN: mean of B02, B03, B04,
B08), Landsat 8 (PAN, B8) and Pléiades Neo (PAN) products inside the SPOT 6 PAN footprint. The
SPOT 6 PAN (orthorectified, 1.5 m) is the reference: it is carried onto each coarse sensor's
grid, and the displacement of the sensor's content relative to SPOT's is measured in metres.

Pléiades Neo is a sensor-geometry product (rational polynomial coefficients, RPCs, and no
map grid): it is orthorectified onto the SPOT grid here, at a constant terrain height. At its
37 degree incidence, a height error moves the result along the viewing direction (about 0.75 m
per metre of height). So its displacement is split into the component along that parallax
direction, which gives the terrain height that removes it, and the component across it, which
is the actual geolocation error.

The Phase 3 reference-image MTF fits (``scripts/measure_mtf.py``) also fitted a shift; they
are printed alongside (converted to the same convention) for comparison.

Windows are independent: they run in parallel processes (``--workers``, one linear-algebra
thread each), with progress and an estimate of the time left.

Examples::

    python scripts/registration_study.py pan-ms
    python scripts/registration_study.py cross-sensor
    python scripts/registration_study.py cross-sensor --windows 9 --workers 8
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import RPCTransformer
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
from threadpoolctl import threadpool_limits

from ipstudio.features.edges import scaled_bands
from ipstudio.features.registration import (
    Grid,
    agree,
    measure_displacement,
    refined_phase_correlation,
    resample_to_grid,
)
from ipstudio.io.samples import available_tiles
from ipstudio.io.sensors import find_band_file, load_sensors
from ipstudio.io.tiling import load_tile_pair
from ipstudio.spatial.filters import gaussian_blur

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "data" / "raw"
SPOT_PAN = "spot6_la_crau_2024/**/IMG_SPOT6_P_*_R1C1.JP2"
PNEO_PAN = "pleiades_neo4_2024/**/IMG_PNEO*_PAN_*_R1C1.JP2"
UTM = "EPSG:32631"
TRUE_COLOUR = ("red", "green", "blue")
#: Constant terrain height for orthorectifying Pléiades Neo, metres above the WGS 84 ellipsoid
#: (RPC heights are ellipsoidal): La Crau lies at 0 to 80 m above sea level, and the geoid is
#: about 50 m above the ellipsoid there.
PNEO_HEIGHT_M = 80.0
GEOID_M = 50.0
#: Two estimates are trusted when the two methods agree within this many pixels or metres
#: (whichever is larger: relief bends a 3 km window of an oblique view by more than 0.5 px).
AGREEMENT_PX, AGREEMENT_M = 0.5, 2.0
#: A window with more pixels at 0 (no data) than this share is skipped.
NODATA_SHARE = 0.02
#: Phase 3 MTF-fit shifts (dx, dy) of the coarse grid, metres (``scripts/measure_mtf.py``).
#: A coarse pixel at (x, y) shows the ground at (x + dx, y + dy): content displaced by -(dx, dy).
PHASE3_SHIFTS = {"sentinel2": (-1.9, 7.5), "landsat8": (-0.8, -4.2)}


def output_dir(study: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return REPO_ROOT / "experiments" / "results" / f"{stamp}_registration_{study}"


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------------------------
# PAN against MS within each tile pair


def ms_components(names: list[str], ms: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Each MS band, the true-colour mean and the mean of all bands (each scaled)."""
    found = [(f"MS {name}", ms[:, :, k]) for k, name in enumerate(names)]
    if set(TRUE_COLOUR) <= set(names):
        rgb = ms[:, :, [names.index(b) for b in TRUE_COLOUR]]
        found.append(("true colour (mean of R, G, B)", scaled_bands(rgb).mean(axis=2)))
    found.append(("all MS bands (mean)", scaled_bands(ms).mean(axis=2)))
    return found


def pan_ms_study(out: Path) -> None:
    rows = []
    for folder, name in available_tiles():
        pair = load_tile_pair(folder, name)
        ms = np.asarray(pair.ms.data, dtype=np.float64)
        pan_grid = Grid.from_affine(pair.pan.transform)
        ms_grid = Grid.from_affine(pair.ms.transform)
        pan = resample_to_grid(pair.pan.data, pan_grid, ms_grid, ms.shape[:2])
        for component, image in ms_components(list(pair.ms.band_names), ms):
            found = measure_displacement(pan, image, ms_grid.pixel)
            for d in found:
                rows.append(
                    {
                        "sensor": folder.name,
                        "component": component,
                        "method": d.method,
                        "right_px": d.right_px,
                        "down_px": d.down_px,
                        "east_m": d.east_m,
                        "north_m": d.north_m,
                        "quality": d.quality,
                        "support": d.support,
                        "reliable": agree(found, AGREEMENT_PX),
                    }
                )
        print(folder.name, "done", flush=True)
    write_csv(rows, out / "pan_ms.csv")
    print(
        f"\n{'sensor':15s} {'component':30s} {'method':18s} {'right, down (MS px)':>20s} "
        f"{'east, north (m)':>16s} {'quality':>7s}"
    )
    for r in rows:
        print(
            f"{r['sensor']:15s} {r['component']:30s} {r['method']:18s} "
            f"{r['right_px']:+9.3f} {r['down_px']:+9.3f} {r['east_m']:+7.2f} {r['north_m']:+7.2f}"
            f" {r['quality']:7.2f}{'' if r['reliable'] else '  unreliable'}"
        )
    print(f"\nresults in {out}")


# --------------------------------------------------------------------------------------------
# Every sensor against SPOT 6 PAN


def spot_window(x0: float, y0: float, side: float) -> tuple[np.ndarray, Grid]:
    """SPOT 6 PAN with top-left corner near ``(x0, y0)`` (metres), and its grid."""
    with rasterio.open(next(RAW.glob(SPOT_PAN))) as pan:
        grid = Grid.from_affine(pan.transform)
        col, row = int((x0 - grid.x0) / grid.pixel), int((grid.y0 - y0) / grid.pixel)
        size = int(np.ceil(side / grid.pixel))
        data = pan.read(1, window=Window(col, row, size, size)).astype(np.float64)
    if (data == 0).mean() > NODATA_SHARE:
        raise ValueError("SPOT window has nodata")
    return data, Grid(grid.x0 + col * grid.pixel, grid.y0 - row * grid.pixel, grid.pixel)


def sensor_window(sensor: str, cx: float, cy: float, side: float) -> tuple[np.ndarray, Grid, Path]:
    """Read a coarse sensor's single-band window centred near ``(cx, cy)``, with its grid."""
    specs = load_sensors(REPO_ROOT / "configs" / "sensors.yaml")
    if sensor == "sentinel2":
        spec, product = specs["sentinel2_l1c"], RAW / "sentinel2_l1c_la_crau_2024"
        files = [f for f in spec.high_res_files if f.bands[0] in ("blue", "green", "red", "nir")]
    else:
        spec, product = specs["landsat8_9_oli"], RAW / "landsat8_la_crau_2024"
        files = [spec.pan]
    stack = []
    for band_file in files:
        with rasterio.open(find_band_file(product, band_file)) as src:
            grid = Grid.from_affine(src.transform)
            n = int(side / grid.pixel)
            col = int((cx - side / 2 - grid.x0) / grid.pixel)
            row = int((grid.y0 - (cy + side / 2)) / grid.pixel)
            stack.append(src.read(1, window=Window(col, row, n, n)).astype(np.float64))
    data = np.mean(stack, axis=0)
    if (np.min(stack, axis=0) == 0).mean() > NODATA_SHARE:
        raise ValueError("sensor window has nodata")
    return data, Grid(grid.x0 + col * grid.pixel, grid.y0 - row * grid.pixel, grid.pixel), product


class RpcOrtho:
    """Orthorectify windows of a sensor-geometry image (RPCs) onto a map grid."""

    def __init__(self, path: Path, decimation: int = 2) -> None:
        self.path = path
        self.decimation = decimation
        with rasterio.open(path) as src:
            self.rpcs = src.rpcs
            self.shape = (src.height, src.width)

    def image_coordinates(
        self, grid: Grid, shape: tuple[int, int], height: float, step: int = 32
    ) -> tuple[np.ndarray, np.ndarray]:
        """Image ``(row, col)`` (GDAL corner convention) of every target pixel centre.

        The RPC mapping is smooth, so it is evaluated every ``step`` pixels and interpolated.
        """
        rows = np.unique(np.r_[np.arange(0, shape[0], step), shape[0] - 1]).astype(float)
        cols = np.unique(np.r_[np.arange(0, shape[1], step), shape[1] - 1]).astype(float)
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        x, y = grid.centres(rr.ravel(), cc.ravel())
        lon, lat = warp_transform(UTM, "EPSG:4326", x, y)
        transformer = RPCTransformer(self.rpcs)
        r, c = transformer.rowcol(lon, lat, zs=np.full(len(lon), height), op=lambda v: v)
        r = np.asarray(r).reshape(rr.shape)
        c = np.asarray(c).reshape(rr.shape)
        tr, tc = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
        at = [np.interp(tr[:, 0], rows, np.arange(len(rows))), None]
        at[1] = np.interp(tc[0], cols, np.arange(len(cols)))
        coords = np.meshgrid(at[0], at[1], indexing="ij")
        return (
            map_coordinates(r, coords, order=1),
            map_coordinates(c, coords, order=1),
        )

    def render(self, grid: Grid, shape: tuple[int, int], heights: list[float]) -> list[np.ndarray]:
        """Render the image on ``grid`` at each constant terrain height (one read for all)."""
        coordinates = [self.image_coordinates(grid, shape, h) for h in heights]
        d = self.decimation
        low = min(r.min() for r, _ in coordinates) - 16
        high = max(r.max() for r, _ in coordinates) + 16
        left = min(c.min() for _, c in coordinates) - 16
        right = max(c.max() for _, c in coordinates) + 16
        row0, col0 = int(low) // d * d, int(left) // d * d
        rows = (int(np.ceil(high)) - row0) // d * d + d
        cols = (int(np.ceil(right)) - col0) // d * d + d
        if row0 < 0 or col0 < 0 or row0 + rows > self.shape[0] or col0 + cols > self.shape[1]:
            raise ValueError("window outside the Pléiades Neo image")
        with rasterio.open(self.path) as src:
            data = src.read(
                1,
                window=Window(col0, row0, cols, rows),
                out_shape=(rows // d, cols // d),
                resampling=Resampling.average,
            ).astype(np.float64)
        if (data == 0).mean() > NODATA_SHARE:
            raise ValueError("Pléiades Neo window has nodata")
        pixel_m = grid.pixel / np.median(np.abs(np.diff(coordinates[0][1][0]))) * d
        data = gaussian_blur(data, max(0.5 * grid.pixel / pixel_m, 0.3))
        # Reduced pixel j covers full-resolution corner coordinates [start + j d, start + (j+1) d).
        return [
            map_coordinates(
                data, [(r - row0) / d - 0.5, (c - col0) / d - 0.5], order=1, mode="nearest"
            )
            for r, c in coordinates
        ]

    def parallax(self, x: float, y: float, height: float, delta: float = 50.0) -> np.ndarray:
        """Displacement (east, north metres) of content per metre of height underestimated.

        Ground at true height ``height + delta`` is seen at image position ``P``; the ortho at
        ``height`` places ``P`` where the RPC at ``height`` maps it.
        """
        transformer = RPCTransformer(self.rpcs)
        (lon,), (lat,) = warp_transform(UTM, "EPSG:4326", [x], [y])
        (r,), (c,) = transformer.rowcol([lon], [lat], zs=[height + delta], op=lambda v: v)
        (lon2,), (lat2,) = transformer.xy([r], [c], zs=[height], offset="ul")
        (x2,), (y2,) = warp_transform("EPSG:4326", UTM, [lon2], [lat2])
        return np.array([x2 - x, y2 - y]) / delta


def _one_thread() -> None:
    threadpool_limits(1)


def cross_window(job: tuple) -> list[dict]:
    """Measure one sensor in one window (runs in a worker process)."""
    sensor, cx, cy, side = job
    rows = []
    base = {"sensor": sensor, "centre_x": cx, "centre_y": cy}
    try:
        if sensor == "pleiades_neo":
            reference, grid = spot_window(cx - side / 2, cy + side / 2, side)
            ortho = RpcOrtho(next(RAW.glob(PNEO_PAN)))
            moving, higher = ortho.render(
                grid, reference.shape, [PNEO_HEIGHT_M, PNEO_HEIGHT_M + 20]
            )
            parallax = ortho.parallax(cx, cy, PNEO_HEIGHT_M)
        else:
            moving, grid, _ = sensor_window(sensor, cx, cy, side)
            margin = 6 * grid.pixel + 30.0
            fine, fine_grid = spot_window(
                grid.x0 - margin, grid.y0 + margin, moving.shape[0] * grid.pixel + 2 * margin
            )
            reference = resample_to_grid(fine, fine_grid, grid, moving.shape)
    except (ValueError, rasterio.errors.RasterioError) as error:
        return [{**base, "method": "skipped", "note": str(error)}]
    found = measure_displacement(reference, moving, grid.pixel)
    for d in found:
        row = {
            **base,
            "method": d.method,
            "east_m": d.east_m,
            "north_m": d.north_m,
            "quality": d.quality,
            "support": d.support,
            "reliable": agree(found, max(AGREEMENT_PX, AGREEMENT_M / grid.pixel)),
            "note": "",
        }
        if sensor == "pleiades_neo":
            unit = parallax / np.linalg.norm(parallax)
            along = d.east_m * unit[0] + d.north_m * unit[1]
            row["across_m"] = d.east_m * -unit[1] + d.north_m * unit[0]
            row["height_m"] = PNEO_HEIGHT_M + along / np.linalg.norm(parallax)
            row["parallax_m_per_m"] = float(np.linalg.norm(parallax))
            if d.method == "phase correlation":  # check the parallax model on real data
                check = refined_phase_correlation(reference, higher)
                moved = np.hypot(check.dx - d.right_px, check.dy - d.down_px) * grid.pixel
                row["check_m_per_m"] = moved / 20.0
        rows.append(row)
    return rows


def spot_valid_mask(factor: int = 32) -> tuple[np.ndarray, Grid]:
    """SPOT 6 PAN pixels with data, on a grid ``factor`` times coarser (the scene is tilted)."""
    with rasterio.open(next(RAW.glob(SPOT_PAN))) as pan:
        overview = pan.read(1, out_shape=(pan.height // factor, pan.width // factor))
        grid = Grid.from_affine(pan.transform)
    return overview > 0, Grid(grid.x0, grid.y0, grid.pixel * pan.width / overview.shape[1])


def window_centres(
    side: float, count: int, bounds: tuple[float, float, float, float], margin: float = 300.0
) -> list[tuple[float, float]]:
    """Spread ``count`` windows inside ``bounds`` (left, bottom, right, top), all on SPOT data.

    Candidates on a fine grid are kept when their window (plus ``margin``) is all SPOT data;
    ``count`` of them are then chosen far apart (greedy farthest-point selection).
    """
    valid, grid = spot_valid_mask()
    left, bottom, right, top = bounds
    half = side / 2 + margin
    xs = np.arange(left + half, right - half + 1, side / 4)
    ys = np.arange(top - half, bottom + half - 1, -side / 4)
    candidates = []
    for y in ys:
        for x in xs:
            r0, c0 = grid.index(x - half, y + half)
            r1, c1 = grid.index(x + half, y - half)
            rows = slice(max(int(r0), 0), int(np.ceil(r1)) + 1)
            cols = slice(max(int(c0), 0), int(np.ceil(c1)) + 1)
            block = valid[rows, cols]
            if r0 >= 0 and c0 >= 0 and r1 < valid.shape[0] and c1 < valid.shape[1] and block.all():
                candidates.append((x, y))
    if not candidates:
        return []
    points = np.array(candidates)
    chosen = [int(np.argmin(np.hypot(*(points - points.mean(axis=0)).T)))]
    distance = np.hypot(*(points - points[chosen[0]]).T)
    while len(chosen) < min(count, len(points)):
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.hypot(*(points - points[chosen[-1]]).T))
    return [tuple(points[k]) for k in chosen]


def cross_sensor_study(out: Path, windows: int, workers: int) -> None:
    with rasterio.open(next(RAW.glob(SPOT_PAN))) as pan:
        spot = tuple(pan.bounds)
    # Pléiades Neo overlaps the northern part of the SPOT scene (from its RPC footprint).
    pneo = (max(spot[0], 659900.0), max(spot[1], 4826200.0), spot[2], min(spot[3], 4837400.0))
    jobs = [("sentinel2", x, y, 4500.0) for x, y in window_centres(4500.0, windows, spot)]
    jobs += [("landsat8", x, y, 4500.0) for x, y in window_centres(4500.0, windows, spot)]
    jobs += [("pleiades_neo", x, y, 3000.0) for x, y in window_centres(3000.0, windows, pneo)]
    print(f"{len(jobs)} windows on {workers} processes", flush=True)
    rows, start = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_one_thread) as pool:
        futures = [pool.submit(cross_window, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            rows += future.result()
            elapsed = time.perf_counter() - start
            eta = elapsed / done * (len(jobs) - done)
            print(
                f"  {done}/{len(jobs)} windows, {elapsed:.0f} s, about {eta:.0f} s left", flush=True
            )
    fields = sorted(
        {k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99
    )
    write_csv([{k: r.get(k, "") for k in fields} for r in rows], out / "cross_sensor.csv")
    summarize(rows)
    print(f"\nresults in {out}")


def summarize(rows: list[dict]) -> None:
    print(
        f"\n{'sensor':13s} {'method':18s} {'windows':>7s} {'east (m)':>17s}"
        f" {'north (m)':>17s} {'quality':>7s}"
    )
    for sensor in ("sentinel2", "landsat8", "pleiades_neo"):
        for method in ("phase correlation", "SIFT + RANSAC"):
            found = [
                r for r in rows if r["sensor"] == sensor and r["method"] == method and r["reliable"]
            ]
            if not found:
                continue
            east = np.array([r["east_m"] for r in found])
            north = np.array([r["north_m"] for r in found])
            spread = lambda v: np.subtract(*np.percentile(v, [75, 25]))  # noqa: E731
            print(
                f"{sensor:13s} {method:18s} {len(found):7d}"
                f" {np.median(east):+7.2f} (IQR {spread(east):4.2f})"
                f" {np.median(north):+7.2f} (IQR {spread(north):4.2f})"
                f" {np.median([r['quality'] for r in found]):7.2f}"
            )
            if sensor == "pleiades_neo":
                across = np.median([r["across_m"] for r in found])
                height = np.median([r["height_m"] for r in found])
                print(
                    f"{'':13s} {'':18s} across the parallax {across:+.2f} m; terrain height that "
                    f"removes the along part {height:.0f} m above the ellipsoid, about "
                    f"{height - GEOID_M:.0f} m above sea level (parallax "
                    f"{found[0]['parallax_m_per_m']:.2f} m per m)"
                )
                checks = [r["check_m_per_m"] for r in found if "check_m_per_m" in r]
                if checks:
                    print(
                        f"{'':13s} {'':18s} parallax measured by orthorectifying 20 m higher:"
                        f" {np.median(checks):.2f} m per m"
                    )
        if sensor in PHASE3_SHIFTS:
            dx, dy = PHASE3_SHIFTS[sensor]
            print(f"{sensor:13s} {'Phase 3 MTF fit':18s} {'':7s} {-dx:+7.2f} {'':10s} {-dy:+7.2f}")
    skipped = [r for r in rows if r["method"] == "skipped"]
    if skipped:
        print(f"\n{len(skipped)} windows skipped (nodata or outside a footprint)")
    weak = [r for r in rows if r["method"] != "skipped" and not r["reliable"]]
    if weak:
        print(
            f"{len(weak) // 2} windows left out: the two methods differ by over"
            f" {AGREEMENT_PX} px and {AGREEMENT_M} m"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study", choices=["pan-ms", "cross-sensor"])
    parser.add_argument("--windows", type=int, default=16, help="Windows per sensor.")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    out = output_dir(args.study)
    if args.study == "pan-ms":
        pan_ms_study(out)
    else:
        cross_sensor_study(out, args.windows, args.workers)


if __name__ == "__main__":
    main()
