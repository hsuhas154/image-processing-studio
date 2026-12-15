"""Restoration page: undo a known blur under noise (inverse, Wiener, constrained least squares).

Two modes:

* **Simulate a degradation.** A region of one band is blurred (sensor-like Gaussian, motion or
  defocus) and noise is added at a chosen BSNR; the restoration is scored against the truth
  (PSNR, SSIM, edge preservation) and the noise estimate is shown next to the true value.
* **Sharpen a real image (MTF compensation).** The blur is the sensor's own, from its MTF at
  Nyquist in ``configs/sensors.yaml``. Products already deconvolved on the ground (SPOT 6/7,
  Pleiades Neo) are flagged: compensating them again over-sharpens.

Automatic settings (noise level, signal spectrum, CLS regularization) are estimated once on a
central region of the band and then held fixed, so a large image processed in blocks is
restored the same way everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import streamlit as st

from ipstudio.app.components import (
    detail_view,
    select_image_source,
    settings_sidebar,
    with_settings_export,
)
from ipstudio.app.processing import (
    Selection,
    choose_component,
    difference_image,
    run,
    show_downloads,
)
from ipstudio.core.blocks import BlockOperation, MemoryModel
from ipstudio.core.paths import CONFIG_DIR
from ipstudio.core.planning import load_memory_policy
from ipstudio.core.types import Raster
from ipstudio.evaluation.image_quality import edge_preservation_index, psnr, ssim
from ipstudio.frequency.presets import load_fft_settings
from ipstudio.io.sensors import SensorSpec, load_sensors
from ipstudio.io.tiling import TilePair
from ipstudio.restoration.degradation import (
    Blur,
    defocus_psf,
    degrade,
    gaussian_sigma_for_mtf,
    motion_psf,
    noise_sigma_for_bsnr,
)
from ipstudio.restoration.inverse_filter import inverse_filter
from ipstudio.restoration.noise import PowerLaw, power_law_spectrum, spectral_noise_sigma
from ipstudio.restoration.wiener import constrained_least_squares, wiener_filter
from ipstudio.visualization.display import fit_for_display, linear_stretch, percentile_limits

MODES = ("Simulate a degradation", "Sharpen a real image (MTF compensation)")
METHODS = (
    "Wiener (automatic)",
    "CLS (automatic)",
    "Wiener (constant K)",
    "Inverse (thresholded)",
    "Inverse (radially limited)",
    "Inverse (naive)",
)
REAL_METHODS = (*METHODS[:2], "Inverse (thresholded)")
#: Thresholds on |H| offered for the thresholded inverse, each shown exactly.
THRESHOLDS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5)
#: Side of the central region used to estimate automatic settings (and to simulate).
ESTIMATION_SIDE = 2048


@dataclass(frozen=True)
class Settings:
    """A restoration method and its settings for one band (automatic ones already estimated)."""

    method: str
    k: float = 1e-3
    threshold: float = 0.05
    cutoff: float = 0.3
    noise_sigma: float | None = None
    spectrum: PowerLaw | None = None
    gamma: float | None = None
    notes: dict = field(default_factory=dict)


@with_settings_export("Restoration")
def render() -> None:
    """Draw the Restoration page."""
    st.title("Restoration")
    settings = load_fft_settings(CONFIG_DIR / "fft.yaml")
    policy = load_memory_policy()
    source = select_image_source()
    if source is None:
        st.info("Choose a satellite tile pair or upload an image in the sidebar.")
        return
    selection = (
        choose_component(source.tile_pair, source.label)
        if source.tile_pair is not None
        else Selection(source.label, source.image)
    )
    mode = settings_sidebar().radio("Mode", MODES)
    if mode == MODES[0]:
        _simulate(selection, policy, settings.display_max_side)
    else:
        _compensate(selection, source.tile_pair, policy, settings.display_max_side)


def _central(data: np.ndarray, side: int) -> np.ndarray:
    height, width = data.shape[:2]
    top, left = max(0, (height - side) // 2), max(0, (width - side) // 2)
    return data[top : top + side, left : left + side]


def _method_controls(sb, methods: tuple[str, ...]) -> Settings:
    method = sb.selectbox("Method", methods)
    if method == "Wiener (constant K)":
        exponent = sb.slider("log10 K", -6.0, 0.0, -3.0, 0.25, help="Noise-to-signal ratio.")
        return Settings(method, k=10**exponent)
    if method == "Inverse (thresholded)":
        threshold = sb.select_slider(
            "Threshold on |H|",
            THRESHOLDS,
            value=0.05,
            format_func=lambda v: f"{v:g}",
            help="Frequencies where the blur keeps less than this share of the contrast are "
            "dropped instead of divided by. Fixed values: a free slider showing two decimals "
            "would hide which value is really in use.",
        )
        return Settings(method, threshold=threshold)
    if method == "Inverse (radially limited)":
        cutoff = sb.slider("Cutoff D0 (cycles/pixel)", 0.05, 0.5, 0.3, 0.01)
        return Settings(method, threshold=0.001, cutoff=cutoff)
    return Settings(method)


def _estimate(band: np.ndarray, blur: Blur, chosen: Settings) -> Settings:
    """Fill in the automatic settings from a central region of ``band``."""
    if chosen.method not in ("Wiener (automatic)", "CLS (automatic)"):
        return chosen
    region = _central(np.asarray(band, dtype=np.float64), ESTIMATION_SIDE)
    sigma = spectral_noise_sigma(region, blur)
    if chosen.method == "Wiener (automatic)":
        spectrum = power_law_spectrum(region, blur, sigma)
        return Settings(chosen.method, noise_sigma=sigma, spectrum=spectrum)
    gamma = constrained_least_squares(region, blur, noise_sigma=sigma).gamma
    return Settings(chosen.method, noise_sigma=sigma, gamma=gamma)


def _restore_band(band: np.ndarray, blur: Blur, s: Settings) -> np.ndarray:
    pad = None  # borders prepared for the blur: mirror padding or edge tapering
    if s.method == "Wiener (automatic)":
        return wiener_filter(
            band, blur, signal_spectrum=s.spectrum, noise_sigma=s.noise_sigma, pad=pad
        )
    if s.method == "CLS (automatic)":
        return constrained_least_squares(
            band, blur, gamma=s.gamma, noise_sigma=s.noise_sigma, pad=pad
        ).image
    if s.method == "Wiener (constant K)":
        return wiener_filter(band, blur, k=s.k, pad=pad)
    if s.method == "Inverse (thresholded)":
        return inverse_filter(band, blur, threshold=s.threshold, pad=pad)
    if s.method == "Inverse (radially limited)":
        return inverse_filter(band, blur, threshold=s.threshold, cutoff=s.cutoff, pad=pad)
    return inverse_filter(band, blur, pad=pad)


def _operation(blurs: list[Blur], settings: list[Settings]) -> BlockOperation:
    """Restore every band with its own blur and fixed settings (block by block if needed)."""

    def func(data: np.ndarray) -> np.ndarray:
        if data.ndim == 2:
            return _restore_band(data, blurs[0], settings[0])
        return np.stack(
            [_restore_band(data[:, :, b], blurs[b], settings[b]) for b in range(data.shape[2])],
            axis=2,
        )

    # A restoration's equivalent kernel reaches several blur widths; the halo covers it.
    halo = max(64, 16 * max(b.reach for b in blurs))
    return BlockOperation(func, halo, "restoration", MemoryModel(8.0, 64.0, pad=halo))


# --- Mode 1: simulate -------------------------------------------------------------------


def _simulate(selection: Selection, policy, max_side: int) -> None:
    sb = settings_sidebar()
    raster = selection.raster
    names = list(raster.band_names)
    band_name = sb.selectbox("Band", names) if len(names) > 1 else names[0]
    data = raster.data if raster.n_bands == 1 else raster.select([band_name]).data
    data = np.asarray(data, dtype=np.float64)
    if len(names) > 1:
        st.caption(
            f"The simulation runs on one band at a time, now {band_name}, so its images are grey: "
            "each band has its own noise and scores. Choose another under Band. Sharpening a "
            "real image processes all bands and shows them in colour."
        )
    side = sb.select_slider("Region (pixels)", [256, 512, 1024, 2048], value=512)
    truth = _central(data, side)
    sb.subheader("Degradation")
    kind = sb.radio("Blur", ["Sensor (Gaussian MTF)", "Motion", "Defocus"])
    if kind == "Sensor (Gaussian MTF)":
        gain = sb.slider("MTF at Nyquist", 0.05, 0.6, 0.15, 0.01)
        blur, blur_label = Blur.from_mtf(gain), f"sensor MTF {gain:.2f}"
    elif kind == "Motion":
        length = sb.slider("Length (pixels)", 1.0, 25.0, 9.0, 0.5)
        angle = sb.slider("Angle (degrees)", 0.0, 180.0, 30.0, 5.0)
        blur, blur_label = (
            Blur(psf=motion_psf(length, angle)),
            f"motion {length:g} px, {angle:g} deg",
        )
    else:
        radius = sb.slider("Radius (pixels)", 1.0, 8.0, 3.0, 0.5)
        blur, blur_label = Blur(psf=defocus_psf(radius)), f"defocus radius {radius:g}"
    bsnr = sb.slider("BSNR (dB)", 10.0, 60.0, 30.0, 1.0, help="Blurred signal over noise.")
    sb.subheader("Restoration")
    chosen = _method_controls(sb, METHODS)

    blurred = _blurred(truth, blur)
    sigma = noise_sigma_for_bsnr(blurred, bsnr)
    degraded = blurred + np.random.default_rng(0).normal(0.0, sigma, blurred.shape)
    estimated = _estimate(degraded, blur, chosen)
    signature = (
        f"{selection.key}|sim|{band_name}|{side}|{blur_label}|{bsnr}|{chosen}|{estimated.gamma}"
    )
    degraded_raster = Raster(degraded, (band_name,))
    output = run(signature, degraded_raster, _operation([blur], [estimated]), policy, max_side)
    restored = output.result if output.result is not None else output.preview
    _simulation_summary(truth, degraded, restored, sigma, estimated, blur_label)
    _panels(
        [("Truth", truth), ("Degraded", degraded), ("Restored", restored)],
        restored - truth,
        "Error: restored - truth (mid-grey = 0)",
        reference=truth,
        max_side=max_side,
    )
    st.subheader("Full-resolution detail")
    lo, hi = percentile_limits(truth)
    detail_view(
        degraded,
        output.read_window,
        key="restoration_sim",
        original_label="Degraded",
        result_display=lambda crop: linear_stretch(crop, lo, hi),
        result_label="truth's display range",
    )
    show_downloads(
        Selection(signature, degraded_raster),
        output,
        signature,
        _stretch(truth),
        file_stem="restored",
    )


def _blurred(truth: np.ndarray, blur: Blur) -> np.ndarray:
    if blur.psf is not None:
        return degrade(truth, blur.psf, boundary="symmetric")
    padded = np.pad(truth, blur.reach, mode="symmetric")
    filtered = np.real(np.fft.ifft2(np.fft.fft2(padded) * blur.otf(padded.shape)))
    return filtered[blur.reach : -blur.reach, blur.reach : -blur.reach]


def _simulation_summary(truth, degraded, restored, sigma, estimated, blur_label) -> None:
    span = float(np.ptp(truth)) or 1.0
    cols = st.columns(4)
    before, after = psnr(truth, degraded, span), psnr(truth, restored, span)
    cols[0].metric("PSNR", f"{after:.1f} dB", f"{after - before:+.1f} dB vs degraded")
    s_before, s_after = ssim(truth, degraded, span), ssim(truth, restored, span)
    cols[1].metric("SSIM", f"{s_after:.3f}", f"{s_after - s_before:+.3f}")
    e_before, e_after = (
        edge_preservation_index(truth, degraded),
        edge_preservation_index(truth, restored),
    )
    cols[2].metric(
        "Edge preservation",
        f"{e_after:.3f}",
        f"{e_after - e_before:+.3f}",
        help="Correlation of the Laplacians of truth and estimate (1: fine structure intact).",
    )
    if estimated.noise_sigma is not None:
        cols[3].metric(
            "Noise sigma: estimated / true",
            f"{estimated.noise_sigma:.2f} / {sigma:.2f}",
            help="Read from the frequencies the blur erased, or from the least-textured "
            "patches when the blur is mild.",
        )
    else:
        cols[3].metric("Noise sigma (true)", f"{sigma:.2f}")
    st.caption(
        f"Blur: {blur_label}. PSNR and SSIM use the truth's value range "
        f"({np.min(truth):.0f} to {np.max(truth):.0f}); deltas compare with the degraded image."
    )


# --- Mode 2: MTF compensation -----------------------------------------------------------


@dataclass(frozen=True)
class BandMtf:
    """The MTF to compensate for one band and how it is known."""

    band: str
    gain: float
    sampling_ratio: float


def _sensor_mtfs(selection: Selection, spec: SensorSpec) -> list[BandMtf | None]:
    """Per-band MTF of the selected component (``None`` for a band without a value)."""
    mtf = spec.mtf
    names = list(selection.raster.band_names)
    pan_ratio = (mtf.native_pan_sampling_m or spec.pan_resolution_m) / spec.pan_resolution_m
    ms_ratio = (mtf.native_ms_sampling_m or spec.ms_resolution_m) / spec.ms_resolution_m
    high_res = set(spec.high_res_band_names)
    result = []
    for name in names:
        if (name == "pan" or (name in high_res and name not in spec.ms_band_names)) and mtf.pan:
            result.append(BandMtf(name, mtf.pan, pan_ratio))
        elif mtf.ms is not None and name in spec.ms_band_names:
            result.append(BandMtf(name, mtf.ms[spec.ms_band_names.index(name)], ms_ratio))
        else:
            result.append(None)
    return result


def _compensate(selection: Selection, pair: TilePair | None, policy, max_side: int) -> None:
    sb = settings_sidebar()
    sensors = load_sensors(CONFIG_DIR / "sensors.yaml")
    raster = selection.raster
    spec = sensors.get(pair.sensor) if pair is not None else None
    if spec is not None:
        mtfs = _sensor_mtfs(selection, spec)
        sensor_name = pair.sensor
    else:  # an upload, or a tile of a sensor not described in sensors.yaml
        choices = ["Custom"] + [n for n, s in sensors.items() if s.mtf.pan]
        sensor_name = sb.selectbox("Sensor MTF", choices)
        spec = sensors.get(sensor_name)
        if spec is not None:
            gain = spec.mtf.pan
        else:
            gain = sb.slider("MTF at Nyquist", 0.05, 0.6, 0.2, 0.01)
        mtfs = [BandMtf(name, gain, 1.0) for name in raster.band_names]
    if any(m is None for m in mtfs):
        missing = [n for n, m in zip(raster.band_names, mtfs, strict=True) if m is None]
        gain = sb.slider(
            f"MTF at Nyquist for {', '.join(missing)} (not in sensors.yaml)", 0.05, 0.6, 0.2, 0.01
        )
        mtfs = [m or BandMtf(n, gain, 1.0) for n, m in zip(raster.band_names, mtfs, strict=True)]
    _mtf_notes(spec)
    chosen = _method_controls(sb, REAL_METHODS)
    blurs = [Blur.from_mtf(m.gain, m.sampling_ratio) for m in mtfs]
    data = np.asarray(raster.data)
    bands = [data] if data.ndim == 2 else [data[:, :, b] for b in range(data.shape[2])]
    settings = [_estimate(band, blur, chosen) for band, blur in zip(bands, blurs, strict=True)]
    signature = f"{selection.key}|mtf|{[(m.band, m.gain, m.sampling_ratio) for m in mtfs]}|{chosen}"
    output = run(signature, raster, _operation(blurs, settings), policy, max_side)

    cols = st.columns(4)
    cols[0].metric("Image size", f"{raster.width} x {raster.height}")
    first = mtfs[0]
    cols[1].metric(
        "MTF compensated",
        f"{first.gain:.3f}" + (" (per band)" if len({m.gain for m in mtfs}) > 1 else ""),
        help="The sensor's MTF at its native Nyquist frequency.",
    )
    cols[2].metric(
        "Blur width",
        f"{gaussian_sigma_for_mtf(first.gain, first.sampling_ratio):.2f} px",
        help="Gaussian PSF width on the product's grid (native sampling taken into account).",
    )
    if settings[0].noise_sigma is not None:
        cols[3].metric("Noise sigma (estimated)", f"{settings[0].noise_sigma:.2f}")
    st.caption(
        f"{chosen.method} on {sensor_name}: processed as {output.plan.summary} in "
        f"{output.seconds:.1f} s; automatic settings estimated on the central "
        f"{ESTIMATION_SIDE} px."
    )
    original = fit_for_display(data, max_side)
    _panels(
        [("Original", original), ("Sharpened", output.preview)],
        output.preview - original,
        "Change: sharpened - original (mid-grey = 0)",
        reference=original,
        max_side=max_side,
    )
    st.subheader("Full-resolution detail")
    detail_view(data, output.read_window, key="restoration_mtf")
    lo, hi = percentile_limits(original)
    show_downloads(
        selection, output, signature, lambda d: linear_stretch(d, lo, hi), file_stem="sharpened"
    )


def _mtf_notes(spec: SensorSpec | None) -> None:
    if spec is None:
        return
    mtf = spec.mtf
    if mtf.restored:
        st.warning(
            "This sensor's products are already restored (deconvolved) on the ground, so the "
            "MTF in sensors.yaml describes the raw instrument. Compensating it again "
            "over-sharpens: amplified noise and halos at edges."
        )
    if mtf.lower_bound:
        st.caption("The MTF value is a measured lower bound; the true sharpness may be higher.")
    if not mtf.measured:
        st.caption("The MTF value is a requirement (lower bound), not a measurement.")
    if mtf.source:
        st.caption(f"MTF source: {mtf.source}.")


# --- Display ----------------------------------------------------------------------------


def _stretch(reference: np.ndarray):
    lo, hi = percentile_limits(reference)
    return lambda data: linear_stretch(data, lo, hi)


def _panels(items, change, change_caption, *, reference, max_side: int) -> None:
    """Images on the reference's display range, then the change."""
    shown = _stretch(fit_for_display(reference, max_side))
    cols = st.columns(len(items) + 1)
    for col, (caption, image) in zip(cols, items, strict=False):
        col.image(shown(fit_for_display(image, max_side)), caption=caption, width="stretch")
    cols[-1].image(
        difference_image(fit_for_display(change, max_side)), caption=change_caption, width="stretch"
    )
