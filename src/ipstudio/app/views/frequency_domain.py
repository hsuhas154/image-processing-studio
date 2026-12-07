"""Frequency Domain page: spectrum, filter design, filtering and high-boost, side by side.

Workflow: pick an input (a satellite tile pair component or an uploaded image), choose an
operation and its parameters in the sidebar, and compare original, spectrum, transfer function
and result. All cutoffs are in cycles per pixel; the equivalent textbook ``D0`` in frequency-index
units for the current image size is shown alongside.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from ipstudio.app.components import image_grid, select_image_source
from ipstudio.core.paths import CONFIG_DIR
from ipstudio.core.types import Raster
from ipstudio.frequency.fft_engine import fft2
from ipstudio.frequency.frequency_filters import FilterSpec, smooth_part_reach
from ipstudio.frequency.highboost import EmphasisFilter, LaplacianSharpening, enhance
from ipstudio.frequency.notch import NotchFilter, detect_periodic_peaks
from ipstudio.frequency.presets import FFTSettings, FrequencyOperation, load_fft_settings
from ipstudio.io.color import rgb_to_gray
from ipstudio.io.image_io import encode_image
from ipstudio.io.raster_io import geotiff_bytes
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


@dataclass(frozen=True)
class Selection:
    """The image to process and how it was obtained."""

    key: str
    raster: Raster


def render() -> None:
    """Draw the Frequency Domain page."""
    st.title("Frequency Domain")
    settings = load_fft_settings(CONFIG_DIR / "fft.yaml")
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
    pad_by_reach = st.sidebar.checkbox(
        "Pad by the filter's reach",
        value=True,
        help="Without padding, the FFT treats the image as periodic and opposite edges leak "
        "into each other (wrap-around).",
    )
    reach = operation.reach(settings.tolerance)
    pad = reach if pad_by_reach else 0

    result = _compute(selection.key, image, operation, pad, representation)
    analysis = _analysis_band(image, representation)
    _show_summary(image, operation, reach, settings)
    _show_panels(image, result, analysis, operation, pad, settings)
    _show_downloads(selection, result)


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
            _analysis_band(image, representation), guard=settings.notch_guard, threshold=threshold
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


@st.cache_data(max_entries=8, show_spinner="Filtering...")
def _filter_cached(
    key: str,
    signature: str,
    pad: int,
    representation: str,
    _image: np.ndarray,
    _operation: FrequencyOperation,
) -> np.ndarray:
    # Arrays and operation objects are not hashed (leading underscore); the cache key is the
    # image key plus the operation's repr, which lists every parameter.
    return enhance(_image, _operation.transfer, pad=pad, representation=representation)


def _compute(
    key: str, image: np.ndarray, operation: FrequencyOperation, pad: int, representation: str
) -> np.ndarray:
    return _filter_cached(key, repr(operation), pad, representation, image, operation)


def _analysis_band(image: np.ndarray, representation: str) -> np.ndarray:
    """Single band whose spectrum is displayed: luma for RGB, the first band otherwise."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 3 and representation == "luminance":
        return rgb_to_gray(image)
    return image[:, :, 0]


def _show_summary(
    image: np.ndarray, operation: FrequencyOperation, reach: int, settings: FFTSettings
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


def _show_panels(
    image: np.ndarray,
    result: np.ndarray,
    analysis: np.ndarray,
    operation: FrequencyOperation,
    pad: int,
    settings: FFTSettings,
) -> None:
    lo, hi = percentile_limits(image)
    max_side = settings.display_max_side
    spectrum = fft2(analysis)
    transfer = operation.transfer(analysis.shape)
    image_grid(
        [
            ("Original", fit_for_display(linear_stretch(image, lo, hi), max_side)),
            (
                "Log magnitude spectrum (centred)",
                fit_for_display(spectrum_image(spectrum), max_side),
            ),
            (
                "Transfer function H (centred, scaled to its maximum)",
                fit_for_display(transfer_image(transfer), max_side),
            ),
            (
                "Result (same display scale as the original)",
                fit_for_display(linear_stretch(result, lo, hi), max_side),
            ),
            ("Filtered spectrum", fit_for_display(spectrum_image(spectrum * transfer), max_side)),
            (
                "Change: result - original (mid-grey = 0)",
                fit_for_display(_difference_image(result - image), max_side),
            ),
        ],
        columns=3,
    )
    if pad == 0:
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


def _difference_image(diff: np.ndarray) -> np.ndarray:
    scale = float(np.percentile(np.abs(diff), 99)) or 1.0
    return np.clip(0.5 + 0.5 * diff / scale, 0.0, 1.0)


def _show_downloads(selection: Selection, result: np.ndarray) -> None:
    st.subheader("Save output")
    raster = selection.raster
    out = raster.with_data(result)
    lo, hi = percentile_limits(raster.data)
    preview = to_uint8(linear_stretch(result, lo, hi))
    if preview.ndim == 3 and preview.shape[2] not in (1, 3):
        preview = preview[:, :, :3]
    cols = st.columns(2)
    cols[0].download_button(
        "Display image (PNG)",
        encode_image(preview, ".png"),
        file_name="filtered.png",
        mime="image/png",
    )
    cols[1].download_button(
        "Values (GeoTIFF, float32)",
        geotiff_bytes(out, "float32"),
        file_name="filtered.tif",
        mime="image/tiff",
    )
