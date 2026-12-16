"""Pan-sharpening whole scenes block by block, in bounded memory.

The methods of :mod:`ipstudio.fusion.pansharpening` need three things at every PAN pixel: the PAN,
its smooth version and the interpolated MS bands. :class:`PanMsSource` serves exactly those for
any window of a delivered product, reading just the PAN and MS pixels they depend on, so a window
comes out the same whether it is read alone or as part of the whole scene. Sharpening is then an
ordinary block operation, planned and run by the shared engine (:mod:`ipstudio.core.execution`).

Two quantities describe the scene as a whole and are measured first, on a sample: the blur between
PAN and MS (:func:`measure_blur`) and the band statistics (:func:`sample_statistics`). They are
then fixed, so no seams appear between blocks.

The PAN can be corrected on the way in, with what a region's run decided (:class:`PanCorrection`).
Stripes are one pattern over the whole scene: their frequencies are refined and their amplitudes
fitted on the whole PAN (:func:`fit_scene_stripes`), then the pattern is subtracted where each
block lies (:class:`StripeCorrection`). Deblurring is a Wiener filter whose noise level and scene
spectrum are fixed beforehand (:class:`DeblurCorrection`), so every block gets the same filter;
a block reads a margin around itself, wide enough that the result inside does not depend on
where the block ends.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Protocol

import numpy as np
from affine import Affine
from scipy.ndimage import distance_transform_edt, minimum_filter

from ipstudio.core.blocks import BlockOperation, MemoryModel
from ipstudio.core.execution import execute
from ipstudio.core.planning import ExecutionPlan, load_memory_policy, plan_execution
from ipstudio.core.statistics import MomentsAccumulator
from ipstudio.features.alignment import align_bands, reach_of
from ipstudio.frequency.interference import SinusoidModel, fit_sinusoids, refine_frequencies
from ipstudio.fusion.atrous import levels_for_ratio
from ipstudio.fusion.pansharpening import METHODS, Prepared, Statistics, apply_method
from ipstudio.fusion.resolution import (
    TRUNCATE,
    Geometry,
    degrade_to_ms,
    estimate_blur,
    upsample_to_pan,
)
from ipstudio.io.block_io import GeoTiffSink, RasterSource
from ipstudio.io.metadata import resolve_radiometry
from ipstudio.io.sensors import SensorSpec, find_band_file
from ipstudio.io.tiling import ms_center_offset
from ipstudio.restoration.boundaries import MIN_PAD
from ipstudio.restoration.degradation import Blur
from ipstudio.restoration.noise import PowerLaw
from ipstudio.restoration.wiener import wiener_filter

__all__ = [
    "DeblurCorrection",
    "PanCorrection",
    "PanMsSource",
    "StripeCorrection",
    "fit_scene_stripes",
    "measure_blur",
    "sample_statistics",
    "sharpen_scene",
    "sharpening_operation",
]

Window = tuple[int, int, int, int]
#: Reflectance is stored in integer files multiplied by this.
REFLECTANCE_SCALE = 10_000.0
#: Stands for missing PAN pixels while the stripes are fitted (reflectance is never this low).
_MISSING = -1.0e9


class PanCorrection(Protocol):
    """A correction of the PAN that any block can apply to itself.

    ``reach`` is the margin (PAN pixels) a block must read around itself for its result to be the
    same as the whole scene's. The call gets the PAN reflectance of a window, where it has data,
    and the window's position in the scene.
    """

    reach: int

    def __call__(self, pan: np.ndarray, valid: np.ndarray, window: Window) -> np.ndarray:
        """Return the corrected PAN of ``window``."""
        ...


@dataclass(frozen=True)
class StripeCorrection:
    """Subtract a periodic pattern fitted in scene coordinates (needs no margin)."""

    model: SinusoidModel
    reach: ClassVar[int] = 0

    def __call__(self, pan: np.ndarray, valid: np.ndarray, window: Window) -> np.ndarray:
        """Return the PAN without the pattern where ``window`` lies."""
        return pan - self.model.pattern(window)


@dataclass(frozen=True)
class DeblurCorrection:
    """Wiener deblurring with a fixed noise level and scene spectrum.

    Fixing both (measured once, on a region) gives every block the same transfer function. The
    margin is the one the Wiener filter pads an image with, beyond which its kernel is negligible.
    """

    blur: Blur
    noise_sigma: float
    spectrum: PowerLaw

    @property
    def reach(self) -> int:
        """Margin a block reads around itself (PAN pixels)."""
        return max(MIN_PAD, 4 * self.blur.reach)

    def __call__(self, pan: np.ndarray, valid: np.ndarray, window: Window) -> np.ndarray:
        """Return the deblurred PAN of ``window``.

        Missing pixels are filled from their nearest valid neighbour first, so the edge of the
        data does not ring like a cliff; they stay missing in the result.
        """
        if not valid.any():
            return pan
        if not valid.all():
            nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
            pan = pan[tuple(nearest)]
        return wiener_filter(
            pan, self.blur, noise_sigma=self.noise_sigma, signal_spectrum=self.spectrum
        )


class PanMsSource:
    """PAN, smooth PAN and interpolated MS reflectances of a product, on the PAN grid.

    ``read`` returns ``(h, w, 2 + bands)`` arrays, all zero where either image has no data. The
    scene is limited to the MS pixels whose whole PAN block was delivered.
    """

    nodata = 0.0

    def __init__(
        self,
        pan: RasterSource,
        ms: RasterSource,
        ratio: int,
        *,
        pan_radiometry: Sequence[tuple[float, float]] | None = None,
        ms_radiometry: Sequence[tuple[float, float]] | None = None,
        nodata: float | None = None,
        sigma: float = 1.0,
    ) -> None:
        self.pan, self.ms, self.file_nodata = pan, ms, nodata
        self._pan_scale = np.array(pan_radiometry or [(1.0, 0.0)] * pan.n_bands).T
        self._ms_scale = np.array(ms_radiometry or [(1.0, 0.0)] * ms.n_bands).T
        # PAN pixel at the corner of MS pixel (0, 0), rounded to a whole pixel.
        col, row = ~pan.transform * (ms.transform * (0, 0))
        corner = (math.floor(row + 0.5), math.floor(col + 0.5))
        first = [max(0, math.ceil(-c / ratio)) for c in corner]
        last = [min(ms.shape[a], (pan.shape[a] - corner[a]) // ratio) for a in (0, 1)]
        if last[0] - first[0] < 8 or last[1] - first[1] < 8:
            raise ValueError("The PAN and MS images have almost no ground in common.")
        self._ms_start = tuple(first)
        self.ms_shape = (last[0] - first[0], last[1] - first[1])
        self._pan_start = tuple(corner[a] + ratio * first[a] for a in (0, 1))
        self.shape = (self.ms_shape[0] * ratio, self.ms_shape[1] * ratio)
        self.n_bands = ms.n_bands + 2
        self.band_names = ms.band_names
        self.crs = pan.crs
        self.transform = pan.transform * Affine.translation(self._pan_start[1], self._pan_start[0])
        ms_transform = ms.transform * Affine.translation(first[1], first[0])
        offset = ms_center_offset(self.transform, ms_transform, ratio)
        self.geometry = Geometry(ratio, offset, sigma)
        self.band_shifts: list[tuple[float, float]] = [(0.0, 0.0)] * ms.n_bands
        self.pan_corrections: list[PanCorrection] = []

    @classmethod
    def open(cls, product_dir: str | Path, sensor: SensorSpec) -> PanMsSource:
        """Open a delivered product (a synthetic PAN is averaged from its bands on the fly)."""
        radiometry = resolve_radiometry(product_dir, sensor)

        def source(files) -> RasterSource:
            names = [band for f in files for band in f.bands]
            return RasterSource([find_band_file(product_dir, f) for f in files], band_names=names)

        def scale(raster: RasterSource) -> list[tuple[float, float]]:
            return [(radiometry[b].gain, radiometry[b].offset) for b in raster.band_names]

        pan, ms = source(sensor.high_res_files), source(sensor.ms)
        return cls(
            pan,
            ms,
            sensor.ratio,
            pan_radiometry=scale(pan),
            ms_radiometry=scale(ms),
            nodata=sensor.nodata,
        )

    def set_blur(self, sigma: float) -> None:
        """Fix the blur between PAN and MS (PAN pixels)."""
        self.geometry = replace(self.geometry, sigma=sigma)

    def read_pan(self, window: Window) -> tuple[np.ndarray, np.ndarray]:
        """PAN reflectance in a window of the common scene, corrected, and where it has data."""
        if not self.pan_corrections:
            return self.read_pan_as_delivered(window)
        reach = sum(c.reach for c in self.pan_corrections)
        row, col, height, width = window
        top, left = min(reach, row), min(reach, col)
        bottom = min(reach, self.shape[0] - row - height)
        right = min(reach, self.shape[1] - col - width)
        wide = (row - top, col - left, height + top + bottom, width + left + right)
        pan, valid = self.read_pan_as_delivered(wide)
        for correction in self.pan_corrections:
            pan = correction(pan, valid, wide)
        cut = (slice(top, top + height), slice(left, left + width))
        return pan[cut], valid[cut]

    def read_pan_as_delivered(self, window: Window) -> tuple[np.ndarray, np.ndarray]:
        """PAN reflectance in a window of the common scene, uncorrected, and where it has data."""
        row, col, height, width = window
        at = (row + self._pan_start[0], col + self._pan_start[1], height, width)
        data = np.atleast_3d(self.pan.read(at))
        valid = np.ones(data.shape[:2], dtype=bool)
        if self.file_nodata is not None:
            valid = ~np.any(data == self.file_nodata, axis=2)
        return (data * self._pan_scale[0] + self._pan_scale[1]).mean(axis=2), valid

    def read_ms(self, window: Window) -> tuple[np.ndarray, np.ndarray]:
        """MS reflectances in a window of the common scene (MS pixels), and where they are."""
        row, col, height, width = window
        pad = reach_of(self.band_shifts)
        top, left = min(pad, row), min(pad, col)
        bottom = min(pad, self.ms_shape[0] - row - height)
        right = min(pad, self.ms_shape[1] - col - width)
        at = (
            row - top + self._ms_start[0],
            col - left + self._ms_start[1],
            height + top + bottom,
            width + left + right,
        )
        data = np.atleast_3d(self.ms.read(at))
        valid = np.ones(data.shape[:2], dtype=bool)
        if self.file_nodata is not None:
            valid = ~np.all(data == self.file_nodata, axis=2)
        bands = data * self._ms_scale[0] + self._ms_scale[1]
        if pad:
            bands = align_bands(bands, self.band_shifts)
            # A shifted pixel mixes its neighbours: one missing value among them spoils it.
            valid = minimum_filter(valid, size=2 * pad + 1, mode="reflect")
        cut = (slice(top, top + height), slice(left, left + width))
        return bands[cut], valid[cut]

    def read(self, window: Window) -> np.ndarray:
        """Return every channel for a window of the PAN grid."""
        ratio = self.geometry.ratio
        starts, sizes = window[:2], window[2:]
        # MS pixels the interpolation reads, then PAN pixels those are degraded from. Cut off at
        # the scene's borders only, where the resampling mirrors.
        low = [max(0, s // ratio - 3) for s in starts]
        high = [
            min(limit, (s + n - 1) // ratio + 4)
            for s, n, limit in zip(starts, sizes, self.ms_shape, strict=True)
        ]
        reach = math.ceil(TRUNCATE * self.geometry.sigma) + ratio + 2
        pan_low = [max(0, ratio * a - reach) for a in low]
        pan_high = [min(n, ratio * b + reach) for n, b in zip(self.shape, high, strict=True)]

        ms_window = (low[0], low[1], high[0] - low[0], high[1] - low[1])
        bands, ms_valid = self.read_ms(ms_window)
        pan_window = (pan_low[0], pan_low[1], pan_high[0] - pan_low[0], pan_high[1] - pan_low[1])
        pan, pan_valid = self.read_pan(pan_window)

        smooth = degrade_to_ms(
            pan,
            self.geometry,
            ms_window[2:],
            origin=(pan_low[0] - ratio * low[0], pan_low[1] - ratio * low[1]),
        )
        origin = (starts[0] - ratio * low[0], starts[1] - ratio * low[1])
        channels = [smooth[:, :, None], bands, ms_valid[:, :, None].astype(np.float64)]
        raised = upsample_to_pan(
            np.concatenate(channels, axis=2), self.geometry, sizes, origin=origin
        )
        cut = tuple(slice(s - a, s - a + n) for s, a, n in zip(starts, pan_low, sizes, strict=True))
        stack = np.dstack([pan[cut], raised[:, :, :-1]])
        # An interpolated value is valid when no missing MS pixel took part in it.
        stack[~pan_valid[cut] | (np.abs(raised[:, :, -1] - 1.0) > 1e-9)] = 0.0
        return stack

    def close(self) -> None:
        """Close the files."""
        self.pan.close()
        self.ms.close()

    def __enter__(self) -> PanMsSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _DeliveredPan:
    """The scene's uncorrected PAN as a block source, missing pixels marked ``_MISSING``."""

    def __init__(self, source: PanMsSource) -> None:
        self._source = source

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)`` of the common scene."""
        return self._source.shape

    def read(self, window: Window) -> np.ndarray:
        """Return the PAN of ``window``."""
        pan, valid = self._source.read_pan_as_delivered(window)
        pan[~valid] = _MISSING
        return pan


def fit_scene_stripes(
    source: PanMsSource,
    frequencies: Sequence[tuple[float, float]],
    *,
    region_side: int,
    workers: int = 4,
) -> SinusoidModel:
    """Fit the stripes found on a region of ``region_side`` PAN pixels to the whole scene.

    A frequency off by a fraction of a region's frequency step drifts by whole periods across
    a scene many times larger, so each one is refined first on the whole PAN, searched over about
    one step of the region. Then the amplitudes and phases are fitted in scene coordinates. The
    three refinements and the fit read the PAN once each.
    """
    pan = _DeliveredPan(source)
    span = max(1.0, max(source.shape) / max(region_side, 1))
    # Grid points half a scene step apart, so the first search cannot step over the peak.
    points = max(17, 4 * math.ceil(span) + 1)
    refined = refine_frequencies(
        pan, frequencies, span_bins=span, points=points, nodata=_MISSING, workers=workers
    )
    return fit_sinusoids(pan, refined, nodata=_MISSING, workers=workers)


def _spread_windows(shape: tuple[int, int], side: int, count: int) -> list[Window]:
    """About ``count`` windows on a regular grid over the scene."""
    side = min(side, *shape)
    per_axis = max(1, round(math.sqrt(count)))
    rows, cols = (np.linspace(0, s - side, per_axis + 2).astype(int)[1:-1] for s in shape)
    return [(int(r), int(c), side, side) for r in rows for c in cols]


def measure_blur(source: PanMsSource, *, side: int = 256, count: int = 9) -> float:
    """Median blur between PAN and MS over windows of ``side`` MS pixels, without missing data."""
    ratio, found = source.geometry.ratio, []
    for row, col, height, width in _spread_windows(source.ms_shape, side, count):
        bands, valid = source.read_ms((row, col, height, width))
        if not valid.all():
            continue
        pan, pan_valid = source.read_pan((row * ratio, col * ratio, height * ratio, width * ratio))
        if pan_valid.all():
            estimate = estimate_blur(pan, bands, ratio, source.geometry.offset)
            if not estimate.at_limit:
                found.append(estimate.sigma)
    if not found:
        raise ValueError("No window of the scene determines the blur between PAN and MS.")
    return float(np.median(found))


def sample_statistics(source: PanMsSource, *, side: int = 512, count: int = 36) -> Statistics:
    """Band statistics from blocks spread over the scene (missing data left out)."""
    moments = MomentsAccumulator(source.n_bands, nodata=source.nodata)
    for window in _spread_windows(source.shape, side, count):
        moments.update(source.read(window))
    if moments.count == 0:
        raise ValueError("The sampled blocks hold no data.")
    return Statistics(moments.mean, moments.covariance)


def sharpening_operation(
    method: str,
    statistics: Statistics,
    ratio: int,
    *,
    strength: float = 1.0,
    scale: float = 1.0,
) -> BlockOperation:
    """Build the block operation that sharpens the stacks of a :class:`PanMsSource`.

    ``scale`` multiplies the reflectances. With a scale above 1 (integer files) results are kept
    at 1 or more, because 0 marks missing data.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {list(METHODS)}; got {method!r}.")
    halo = 0
    if method.startswith(("A trous", "PCA + a trous")):
        halo = 2 * (2 ** levels_for_ratio(ratio) - 1)
    elif method.startswith("DWT"):
        halo = 16 * ratio  # a multiple of the decimation, so every block shares one grid

    def run(stack: np.ndarray) -> np.ndarray:
        fused = apply_method(method, Prepared.from_stack(stack), statistics, ratio, strength)
        return np.maximum(fused * scale, 1.0) if scale > 1 else fused * scale

    return BlockOperation(run, halo, name=method, memory=MemoryModel(per_band=24.0, work=48.0))


def sharpen_scene(
    product_dir: str | Path,
    sensor: SensorSpec,
    out: str | Path,
    *,
    method: str,
    strength: float = 1.0,
    sigma: float | None = None,
    band_shifts: Sequence[tuple[float, float]] | None = None,
    stripes: Sequence[tuple[float, float]] | None = None,
    region_side: int = 0,
    deblur: DeblurCorrection | None = None,
    started: Callable[[PanMsSource, ExecutionPlan], None] | None = None,
    progress: Callable[[int, int], None] | None = None,
    note: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Sharpen a whole delivered scene into a GeoTIFF, within the project's memory policy.

    Reflectances are stored as 16-bit integers multiplied by ``REFLECTANCE_SCALE``, 0 marking
    missing data. ``sigma`` is the blur between PAN and MS in PAN pixels (measured on the scene by
    default); ``band_shifts`` are displacements ``(dy, dx)`` in MS pixels to undo.

    The PAN is corrected first when asked: ``stripes`` are the frequencies (cycles per pixel) of a
    pattern found on a region of ``region_side`` PAN pixels, refitted to the whole scene; then
    ``deblur`` is applied. ``sigma`` should then be the blur measured after the corrections.

    ``started`` is told the opened source and the execution plan before the long part begins,
    and ``note`` gets one line about each step before it. Returns a record of the run.
    """
    tell = note or (lambda line: None)
    with PanMsSource.open(product_dir, sensor) as source:
        if band_shifts is not None:
            source.band_shifts = [(float(dy), float(dx)) for dy, dx in band_shifts]
        stripe_record = None
        if stripes:
            tell("fitting the stripes to the whole PAN (four passes over it)")
            model = fit_scene_stripes(source, stripes, region_side=region_side)
            source.pan_corrections.append(StripeCorrection(model))
            stripe_record = {
                "frequencies": [list(f) for f in model.frequencies],
                "amplitudes": model.amplitudes()[0].tolist(),
            }
        if deblur is not None:
            source.pan_corrections.append(deblur)
        source.set_blur(sigma or measure_blur(source))
        operation = sharpening_operation(
            method,
            sample_statistics(source),
            source.geometry.ratio,
            strength=strength,
            scale=REFLECTANCE_SCALE,
        )
        # Reading a block also holds the PAN, the MS pixels and the resampling's copies, and a
        # deblurred PAN its padded complex spectrum.
        plan = plan_execution(
            source.shape,
            source.n_bands,
            operation,
            load_memory_policy(),
            read_bytes_per_pixel=8.0 * 3 * source.n_bands + (64.0 if deblur else 0.0),
        )
        if started:
            started(source, plan)
        with GeoTiffSink(
            out,
            *source.shape,
            len(source.band_names),
            "uint16",
            transform=source.transform,
            crs=source.crs,
            nodata=source.nodata,
            band_names=source.band_names,
        ) as sink:
            execute(source, operation, sink, plan, nodata=source.nodata, progress=progress)
        return {
            "method": method,
            "strength": strength,
            "blur_pan_px": round(source.geometry.sigma, 4),
            "grid_offset_pan_px": list(source.geometry.offset),
            "band_shifts_ms_px": [list(s) for s in source.band_shifts],
            "stripes": stripe_record,
            "deblurred": deblur is not None,
            "bands": list(source.band_names),
            "shape": list(source.shape),
            "reflectance_scale": REFLECTANCE_SCALE,
            "plan": plan.as_dict(),
        }
