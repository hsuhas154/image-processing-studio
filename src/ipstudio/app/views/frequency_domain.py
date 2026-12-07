"""Frequency Domain page: spectrum, filter design, filtering and high-boost, side by side.

Workflow: pick an input (a satellite tile pair component or an uploaded image), choose an
operation in the sidebar, and compare original, spectrum, transfer function and result.

Images of any size are handled under the shared memory policy (``configs/processing.yaml``):
the planner processes the image whole when it fits the budget and in blocks otherwise, exactly
as ``scripts/filter_scene.py`` does. All panels are built from display-size previews; spectra
of large images are averaged over tiles (Welch) and labelled as such.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from ipstudio.app.components import image_grid, select_image_source
from ipstudio.app.runs import RunOutput, run_operation, save_output
from ipstudio.core.paths import CONFIG_DIR
from ipstudio.core.planning import MemoryPolicy, load_memory_policy
from ipstudio.core.types import Raster
from ipstudio.frequency.fft_engine import averaged_power_spectrum, fft2
from ipstudio.frequency.frequency_filters import FilterSpec, smooth_part_reach
from ipstudio.frequency.highboost import EmphasisFilter, LaplacianSharpening
from ipstudio.frequency.notch import NotchFilter, detect_periodic_peaks
from ipstudio.frequency.presets import (
    FFTSettings,
    FrequencyOperation,
    load_fft_settings,
    to_block_operation,
)
from ipstudio.io.color import LUMA_WEIGHTS
from ipstudio.io.image_io import encode_image
from ipstudio.io.tiling import TilePair
from ipstudio.visualization.display import (
    fit_for_display,
    linear_stretch,
    percentile_limits,
    to_uint8,
)
from ipstudio.visualization.spectra import radial_profile, spectrum_image, transfer_image

OPERATIONS = (
    "Low-pass",
    "High-pass",
    "Band-pass",
    "Band-reject",
    "High-boost",
    "High-frequency emphasis",
    "Laplacian sharpening",
    "Notch reject (auto-detect)",
)
FILTER_KINDS = {
    "Low-pass": "lowpass",
    "High-pass": "highpass",
    "Band-pass": "bandpass",
    "Band-reject": "bandreject",
}
#: Images up to this many pixels get an exact full-resolution spectrum panel.
EXACT_SPECTRUM_PIXELS = 4_000_000
WELCH_TILE = 1024


@dataclass(frozen=True)
class Selection:
    """The image to process and a key identifying it."""

    key: str
    raster: Raster


def render() -> None:
    """Draw the Frequency Domain page."""
    st.title("Frequency Domain")
    settings = load_fft_settings(CONFIG_DIR / "fft.yaml")
    policy = load_memory_policy()
    source = select_image_source()
    if source is None:
        st.info("Choose a satellite tile pair or upload an image in the sidebar.")
        return
    selection = (
        _choose_component(source.tile_pair, source.label)
        if source.tile_pair is not None
        else Selection(source.label, source.image)
    )
    image = selection.raster.data

    operation, representation = _sidebar_controls(image, settings)
    if operation is None:
        return
    reach = operation.reach(settings.tolerance)
    pad_by_reach = st.sidebar.checkbox(
        "Pad by the filter's reach",
        value=True,
        help="Without padding, the FFT treats the image as periodic and opposite edges leak "
        "into each other (wrap-around). Only available for images processed whole.",
    )
    block_op = to_block_operation(
        operation,
        representation=representation,
        tolerance=settings.tolerance,
        pad=None if pad_by_reach else 0,
    )
    signature = f"{selection.key}|{operation!r}|{representation}|pad={block_op.halo}"
    output = _run(signature, selection.raster, block_op, policy, settings.display_max_side)
    if output.plan.strategy == "blocked" and not pad_by_reach:
        st.warning(
            "This image is processed in blocks, which always need padding; "
            "showing the padded result."
        )
        block_op = to_block_operation(
            operation, representation=representation, tolerance=settings.tolerance
        )
        signature = f"{selection.key}|{operation!r}|{representation}|pad={block_op.halo}"
        output = _run(signature, selection.raster, block_op, policy, settings.display_max_side)

    _show_summary(image, operation, reach, settings, output)
    _show_panels(image, output, operation, representation, settings, padded=block_op.halo > 0)
    _show_downloads(selection, output, signature)


def _choose_component(pair: TilePair, label: str) -> Selection:
    """Let the user pick PAN, one MS band or an MS composite from a tile pair."""
    options = {"PAN": pair.pan}
    ms = pair.ms
    for name in ms.band_names:
        options[f"MS band: {name}"] = ms.select([name])
    if {"red", "green", "blue"} <= set(ms.band_names):
        options["MS true colour (red, green, blue)"] = ms.select(["red", "green", "blue"])
    choice = st.sidebar.selectbox("Component", list(options))
    return Selection(f"{label}|{choice}", options[choice])


def _sidebar_controls(
    image: np.ndarray, settings: FFTSettings
) -> tuple[FrequencyOperation | None, str]:
    """Operation and parameter widgets; returns the configured operation."""
    sb = st.sidebar
    sb.subheader("Operation")
    name = sb.selectbox("Type", OPERATIONS, index=4)
    representation = settings.representation
    if image.ndim == 3 and image.shape[2] == 3:
        representation = sb.radio(
            "Colour handling",
            ["luminance", "per_band"],
            index=0 if settings.representation == "luminance" else 1,
            help="luminance: filter only the luma (Y) of YCbCr; per_band: filter R, G, B "
            "separately (amplifies chroma noise when sharpening).",
        )

    if name == "Laplacian sharpening":
        amount = sb.slider("Amount c", 0.0, 2.0, 0.5, 0.05)
        return LaplacianSharpening(amount), representation
    if name.startswith("Notch"):
        radius = sb.slider("Notch radius (cycles/pixel)", 0.005, 0.1, settings.notch_radius, 0.005)
        threshold = sb.slider(
            "Detection threshold (robust sigma)", 3.0, 15.0, settings.notch_threshold, 0.5
        )
        peaks = detect_periodic_peaks(
            image,
            guard=settings.notch_guard,
            threshold=threshold,
            tile=WELCH_TILE,
            band=_analysis_band_fn(image, representation),
        )
        st.session_state["notch_peaks"] = peaks
        if not peaks:
            st.success("No periodic-noise peaks detected at this threshold; nothing to remove.")
            return None, representation
        return NotchFilter.from_peaks(peaks, radius=radius), representation

    family = sb.selectbox("Family", ["gaussian", "butterworth", "ideal"])
    order = sb.slider("Butterworth order n", 1, 10, 2) if family == "butterworth" else 2
    if name in ("Band-pass", "Band-reject"):
        cutoff = sb.slider("Band centre C (cycles/pixel)", 0.02, 0.6, 0.2, 0.005)
        width = sb.slider("Band width W (cycles/pixel)", 0.005, 0.3, 0.05, 0.005)
        return FilterSpec(FILTER_KINDS[name], family, cutoff, order, width), representation
    cutoff = sb.slider("Cutoff D0 (cycles/pixel)", 0.005, 0.5, 0.08, 0.005)
    if name in FILTER_KINDS:
        return FilterSpec(FILTER_KINDS[name], family, cutoff, order), representation
    if name == "High-boost":
        boost = sb.slider(
            "Boost factor A",
            1.0,
            5.0,
            2.0,
            0.1,
            help="H = 1 + (A - 1) H_hp. A = 1: unchanged; A = 2: unsharp masking.",
        )
        return EmphasisFilter.highboost(family, cutoff, boost, order), representation
    k1 = sb.slider("k1 (kept low frequencies)", 0.0, 2.0, 0.5, 0.05)
    k2 = sb.slider("k2 (high-frequency gain)", 0.0, 5.0, 2.0, 0.1)
    return EmphasisFilter(family, cutoff, k1, k2, order), representation


@st.cache_resource(max_entries=1, show_spinner="Filtering...")
def _run_cached(
    signature: str, _raster: Raster, _operation, _policy: MemoryPolicy, max_side: int
) -> RunOutput:
    # One cached output at a time: a whole-image result can be large, and caching more would
    # hold memory the planner has not budgeted for. The signature lists every parameter.
    return run_operation(_raster, _operation, _policy, signature=signature, max_side=max_side)


def _run(
    signature: str, raster: Raster, operation, policy: MemoryPolicy, max_side: int
) -> RunOutput:
    # Release the previous output before computing a new one, so two full-size results are
    # never alive at the same time.
    if st.session_state.get("frequency_signature") != signature:
        _run_cached.clear()
        st.session_state["frequency_signature"] = signature
    return _run_cached(signature, raster, operation, policy, max_side)


def _analysis_band_fn(image: np.ndarray, representation: str):
    """Return a function giving the band whose spectrum is analysed (luma or the first band)."""
    if image.ndim == 2:
        return None
    if image.shape[2] == 3 and representation == "luminance":
        return lambda tile: tile @ LUMA_WEIGHTS
    return lambda tile: tile[:, :, 0]


def _show_summary(
    image: np.ndarray,
    operation: FrequencyOperation,
    reach: int,
    settings: FFTSettings,
    output: RunOutput,
) -> None:
    cols = st.columns(4)
    cols[0].metric("Image size", f"{image.shape[1]} x {image.shape[0]}")
    cols[1].metric("Kernel reach (padding)", f"{reach} px")
    if isinstance(operation, (FilterSpec, EmphasisFilter)):
        spec = operation if isinstance(operation, FilterSpec) else operation.highpass
        d0_rows, d0_cols = spec.index_units(image.shape[:2])
        cols[2].metric(
            "Textbook D0 (index units)",
            f"{d0_rows:.1f} / {d0_cols:.1f}",
            help="D0 = cutoff x size, for rows / columns of this image.",
        )
        local = smooth_part_reach(spec, tolerance=settings.tolerance)[1]
        cols[3].metric("Kernel is local", "yes" if local else "no (ringing tails)")
    elif isinstance(operation, NotchFilter):
        cols[2].metric("Notch pairs removed", len(operation.centers))
    st.caption(f"Processed as {output.plan.summary} in {output.seconds:.1f} s.")


def _show_panels(
    image: np.ndarray,
    output: RunOutput,
    operation: FrequencyOperation,
    representation: str,
    settings: FFTSettings,
    *,
    padded: bool,
) -> None:
    original = fit_for_display(image, settings.display_max_side)
    lo, hi = percentile_limits(original)
    spectrum, transfer, filtered, spectrum_label = _spectra(image, operation, representation)
    image_grid(
        [
            ("Original", linear_stretch(original, lo, hi)),
            (spectrum_label, spectrum),
            ("Transfer function H (centred, scaled to its maximum)", transfer),
            ("Result (same display scale as the original)", linear_stretch(output.preview, lo, hi)),
            ("Filtered spectrum", filtered),
            (
                "Change: result - original (mid-grey = 0)",
                _difference_image(output.preview - original),
            ),
        ],
        columns=3,
    )
    if not padded:
        st.warning("No padding: look for brightness leaking in from the opposite edges.")
    if isinstance(operation, FilterSpec):
        d, h = radial_profile(operation.response)
        st.subheader("Radial response H(D)")
        st.line_chart(pd.DataFrame({"gain": h}, index=pd.Index(d, name="cycles per pixel")))
    peaks = st.session_state.get("notch_peaks") if isinstance(operation, NotchFilter) else None
    if peaks:
        st.subheader("Detected periodic peaks")
        st.dataframe(
            pd.DataFrame(
                [
                    {"fu": p.fu, "fv": p.fv, "period (px)": p.period_pixels, "score": p.prominence}
                    for p in peaks
                ]
            ),
            hide_index=True,
        )
        st.caption(
            "Regular ground structures (crop rows, greenhouses) also produce peaks; "
            "check the spectrum before removing them."
        )


def _spectra(image: np.ndarray, operation: FrequencyOperation, representation: str):
    """Spectrum, transfer function and filtered spectrum panels (display arrays)."""
    band_fn = _analysis_band_fn(image, representation)
    pixels = image.shape[0] * image.shape[1]
    if pixels <= EXACT_SPECTRUM_PIXELS:
        analysis = np.asarray(band_fn(image) if band_fn else image, dtype=np.float64)
        spectrum = fft2(analysis)
        transfer = operation.transfer(analysis.shape)
        return (
            spectrum_image(spectrum),
            transfer_image(transfer),
            spectrum_image(spectrum * transfer),
            "Log magnitude spectrum (centred)",
        )
    power = averaged_power_spectrum(image, WELCH_TILE, band=band_fn)
    transfer = operation.transfer(power.shape)
    amplitude = np.sqrt(power)
    return (
        spectrum_image(amplitude),
        transfer_image(transfer),
        spectrum_image(amplitude * np.abs(transfer)),
        f"Log magnitude spectrum, averaged over {WELCH_TILE} px tiles (centred)",
    )


def _difference_image(diff: np.ndarray) -> np.ndarray:
    scale = float(np.percentile(np.abs(diff), 99)) or 1.0
    return np.clip(0.5 + 0.5 * diff / scale, 0.0, 1.0)


def _show_downloads(selection: Selection, output: RunOutput, signature: str) -> None:
    st.subheader("Save output")
    original = fit_for_display(selection.raster.data)
    lo, hi = percentile_limits(original)
    preview = to_uint8(linear_stretch(output.preview, lo, hi))
    if preview.ndim == 3 and preview.shape[2] not in (1, 3):
        preview = preview[:, :, :3]
    cols = st.columns(2)
    cols[0].download_button(
        "Preview image (PNG)",
        encode_image(preview, ".png"),
        file_name="filtered_preview.png",
        mime="image/png",
    )
    if cols[1].button("Save full-resolution values (GeoTIFF, float32)"):
        path = save_output(output, selection.raster, signature)
        size_mb = path.stat().st_size / 1e6
        st.success(f"Saved to {path} ({size_mb:.0f} MB).")
        if size_mb <= 500:
            st.download_button(
                "Download GeoTIFF", data=path.read_bytes, file_name=path.name, mime="image/tiff"
            )
        else:
            st.caption("Large file: open it from the path above (for example in QGIS).")
