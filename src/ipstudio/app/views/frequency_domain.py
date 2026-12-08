"""Frequency Domain page: spectrum, filter design, filtering and high-boost, side by side.

Workflow: pick an input (a satellite tile pair component or an uploaded image), choose an
operation in the sidebar, and compare original, spectrum, transfer function and result.

Images of any size are handled under the shared memory policy (``configs/processing.yaml``):
the planner processes the image whole when it fits the budget and in blocks otherwise, exactly
as ``scripts/filter_scene.py`` does. All panels are built from display-size previews; spectra
of large images are averaged over tiles (Welch) and labelled as such.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ipstudio.app.components import detail_view, select_image_source
from ipstudio.app.runs import RunOutput, result_equalization, run_operation, save_output
from ipstudio.core.paths import CONFIG_DIR
from ipstudio.core.planning import MemoryPolicy, load_memory_policy
from ipstudio.core.types import Raster
from ipstudio.frequency.fft_engine import analysis_amplitude
from ipstudio.frequency.frequency_filters import FilterSpec, smooth_part_reach
from ipstudio.frequency.highboost import EmphasisFilter, LaplacianSharpening
from ipstudio.frequency.interference import InterferenceRemoval, remove_interference
from ipstudio.frequency.notch import NotchFilter, PeriodicPeak, detect_periodic_peaks
from ipstudio.frequency.presets import (
    FFTSettings,
    FrequencyOperation,
    load_fft_settings,
    to_block_operation,
)
from ipstudio.io.color import LUMA_WEIGHTS
from ipstudio.io.image_io import encode_image
from ipstudio.io.tiling import TilePair
from ipstudio.spatial.histogram import EqualizationMap
from ipstudio.visualization.display import (
    finest_visible_period,
    fit_for_display,
    linear_stretch,
    percentile_limits,
    to_uint8,
)
from ipstudio.visualization.spectra import (
    gain_panel,
    radial_profile,
    spectrum_panel,
    spectrum_panel_figure,
    zoom_extent,
)

RESULT_DISPLAYS = ("Original's range", "Result's own range", "Equalized")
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
#: Approximate on-screen width of one of the three panel columns (wide layout).
PANEL_WIDTH_PX = 480
WELCH_TILE = 1024
# Frequencies step by 0.005: show three decimals (the default of two shows 0.025 as 0.03).
FREQUENCY_FORMAT = "%.3f"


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

    operation, representation = _sidebar_controls(image, settings, selection.key)
    if operation is None:  # notch filtering found nothing to remove
        _show_input_only(image, representation, settings)
        return
    reach = operation.reach(settings.tolerance)
    # The fitted-sinusoid removal evaluates its model exactly up to the borders: no padding.
    pad_by_reach = isinstance(operation, InterferenceRemoval) or st.sidebar.checkbox(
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
    show_result = _show_panels(
        image,
        output,
        operation,
        representation,
        settings,
        padded=block_op.halo > 0,
        nodata=selection.raster.nodata,
    )
    _show_downloads(selection, output, signature, show_result)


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
    image: np.ndarray, settings: FFTSettings, image_key: str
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
        return _notch_controls(image, settings, image_key, representation), representation

    family = sb.selectbox("Family", ["gaussian", "butterworth", "ideal"])
    order = sb.slider("Butterworth order n", 1, 10, 2) if family == "butterworth" else 2
    if name in ("Band-pass", "Band-reject"):
        cutoff = sb.slider(
            "Band centre C (cycles/pixel)", 0.02, 0.6, 0.2, 0.005, format=FREQUENCY_FORMAT
        )
        width = sb.slider(
            "Band width W (cycles/pixel)", 0.005, 0.3, 0.05, 0.005, format=FREQUENCY_FORMAT
        )
        return FilterSpec(FILTER_KINDS[name], family, cutoff, order, width), representation
    cutoff = sb.slider(
        "Cutoff D0 (cycles/pixel)",
        0.005,
        0.5,
        0.08,
        0.005,
        format=FREQUENCY_FORMAT,
        help="Spatial period at the cutoff = 1 / D0 pixels. To reproduce a D0 given in "
        "frequency-index units (as in the original app), use D0 / image size: "
        "D0 / height for rows, D0 / width for columns.",
    )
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
    height, width = image.shape[:2]
    cols = st.columns(4)
    cols[0].metric("Image size", f"{width} x {height}")
    if isinstance(operation, InterferenceRemoval):
        cols[1].metric(
            "Weight window",
            f"{operation.window} px",
            help="Neighbourhood of the optimum weights: at least one period of the slowest "
            "component. Blocks overlap by half of it.",
        )
    else:
        cols[1].metric("Kernel reach (padding)", f"{reach} px")
    if isinstance(operation, (FilterSpec, EmphasisFilter)):
        spec = operation if isinstance(operation, FilterSpec) else operation.highpass
        d0_rows, d0_cols = spec.index_units(image.shape[:2])
        cols[2].metric(
            "Textbook D0 (index units)",
            f"{d0_cols:.1f} x {d0_rows:.1f}",
            help="D0 = cutoff x size: across the width x down the height, in the same order "
            "as the image size.",
        )
        local = smooth_part_reach(spec, tolerance=settings.tolerance)[1]
        cols[3].metric("Kernel is local", "yes" if local else "no (ringing tails)")
    elif isinstance(operation, (NotchFilter, InterferenceRemoval)):
        cols[2].metric("Periodic components removed", len(operation.centers))

    acting, label = _acting_period(operation)
    visible = finest_visible_period(width, PANEL_WIDTH_PX)
    # Filled left to right, so no slot is left empty when an operation has no acting period.
    metrics = []
    if acting is not None:
        metrics.append(
            (
                label,
                f"{acting:.1f} px",
                "Spatial period where the operation acts: 1 / frequency, in pixels (the cutoff, "
                "band centre or notch position).",
            )
        )
    metrics.append(
        (
            "Finest detail the panels show",
            f"{visible:.0f} px",
            f"Each panel shows the whole image about {PANEL_WIDTH_PX} pixels wide; anything "
            "finer than two screen pixels is averaged away.",
        )
    )
    for column, (name, value, help_text) in zip(st.columns(4), metrics, strict=False):
        column.metric(name, value, help=help_text)
    st.caption(f"Processed as {output.plan.summary} in {output.seconds:.1f} s.")
    if acting is not None and acting < visible:
        st.warning(
            f"This operation acts at a period of {acting:.1f} px, but at this size the panels "
            f"show nothing finer than about {visible:.0f} px, so most of the effect is "
            "invisible above. Use the full-resolution detail view below."
        )


REMOVAL_METHODS = ("Fitted sinusoids, optimum weighting", "Notch filter")


def _notch_controls(
    image: np.ndarray, settings: FFTSettings, image_key: str, representation: str
) -> FrequencyOperation | None:
    """Detect periodic noise, let the user choose peaks and method; ``None`` if nothing to do."""
    sb = st.sidebar
    method = sb.radio(
        "Removal method",
        REMOVAL_METHODS,
        help="Fitted sinusoids: least-squares sinusoids at the detected frequencies, "
        "subtracted with locally optimal weights (optimum notch filtering). Exact up to the "
        "borders and adapts where the image is clipped. Notch filter: zeroes small discs "
        "around the peaks in the spectrum.",
    )
    radius = sb.slider(
        "Notch radius (cycles/pixel)",
        0.002,
        0.05,
        settings.notch_radius,
        0.001,
        format=FREQUENCY_FORMAT,
        help="Each notch is capped at a quarter of its distance from the centre of the "
        "spectrum, so no notch dims the image's mean brightness. With fitted sinusoids the "
        "radius only affects the notch panels drawn for reference.",
    )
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
        st.success(
            f"No periodic-noise peaks detected at threshold {threshold:g}; nothing to "
            "remove. Below are the image and the spectrum the detector examined."
        )
        return None
    labels = {_peak_label(p): p for p in peaks}
    chosen = sb.multiselect(
        "Peaks to remove",
        list(labels),
        default=list(labels),
        help="Letters are peaks found directly; combinations such as 2A - B are harmonics "
        "and mixing products that appear when the noise is clipped. Deselect a peak that "
        "belongs to the scene (crop rows, building facades).",
    )
    st.session_state["notch_selected"] = chosen
    selected = [labels[label] for label in chosen]
    if not selected:
        st.info("No peaks selected; nothing to remove.")
        return None
    if method == REMOVAL_METHODS[1]:
        return NotchFilter.from_peaks(selected, radius=radius)
    restore = sb.checkbox(
        "Restore clipped pixels",
        value=True,
        help="Where the noisy image is clipped (pure white or black, or the few levels next to "
        "them in a JPEG), the true values are lost. Restore them from unclipped neighbours on "
        "the same side of the range, never beyond what the clipping allows.",
    )
    signature = f"{image_key}|{selected!r}|{radius}|restore={restore}"
    return _fitted_removal(image, selected, radius, restore, signature)


def _fitted_removal(
    image: np.ndarray, peaks: list[PeriodicPeak], radius: float, restore: bool, signature: str
) -> InterferenceRemoval:
    """Fit the interference once per image and selection (a few passes over the image)."""
    cached = st.session_state.get("interference_fit")
    if cached is None or cached[0] != signature:
        with st.spinner("Fitting the periodic noise..."):
            removal = remove_interference(image, peaks, radius=radius, restore_clipped=restore)
            cached = (signature, removal)
        st.session_state["interference_fit"] = cached
    return cached[1]


def _peak_label(peak: PeriodicPeak) -> str:
    return f"{peak.origin} ({peak.period_pixels:.1f} px)"


def _show_peaks(peaks: list[PeriodicPeak], operation: FrequencyOperation) -> None:
    """Table of detected peaks: which were removed and, for fitted sinusoids, their amplitude."""
    st.subheader("Detected periodic peaks")
    chosen = list(st.session_state.get("notch_selected", []))
    amplitude: dict[str, float] = {}
    if isinstance(operation, InterferenceRemoval):
        # Model frequencies follow the order of the selection.
        per_peak = operation.model.amplitudes().mean(axis=0)
        amplitude = {label: float(a) for label, a in zip(chosen, per_peak, strict=True)}
    rows = []
    for peak in peaks:
        label = _peak_label(peak)
        row = {
            "peak": peak.origin,
            "removed": "yes" if label in chosen else "no",
            "vertical (cycles/px)": round(peak.fu, 5),
            "horizontal (cycles/px)": round(peak.fv, 5),
            "period (px)": round(peak.period_pixels, 2),
            "score": round(peak.prominence, 2),
        }
        if amplitude:
            row["fitted amplitude"] = round(amplitude[label], 2) if label in amplitude else None
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if isinstance(operation, InterferenceRemoval) and operation.restores_clipping:
        clip = operation.clip
        parts = []
        if clip.low is not None:
            parts.append(f"{clip.low_fraction:.1%} at or below {clip.low:g}")
        if clip.high is not None:
            parts.append(f"{clip.high_fraction:.1%} at or above {clip.high:g}")
        st.caption(
            f"Clipped pixels restored from their neighbours: {' and '.join(parts)}. Their true "
            "values were lost in the noisy image; the restoration respects the bound the "
            "clipping implies."
        )
    st.caption(
        "Frequencies in cycles per pixel; score in robust standard deviations above the local "
        "background; fitted amplitude in image units (mean over bands). Regular ground "
        "structures (crop rows, greenhouses, facades) also produce peaks: check the spectrum "
        "and deselect them in the sidebar."
    )


def _acting_period(operation: FrequencyOperation) -> tuple[float | None, str]:
    """Spatial period (pixels) where the operation acts, and the metric label for it."""
    if isinstance(operation, EmphasisFilter):
        return 1.0 / operation.cutoff, "Boosts detail finer than"
    if isinstance(operation, FilterSpec):
        labels = {
            "lowpass": "Removes detail finer than",
            "highpass": "Keeps only detail finer than",
            "bandpass": "Keeps a band centred on period",
            "bandreject": "Removes a band centred on period",
        }
        return 1.0 / operation.cutoff, labels[operation.kind]
    if isinstance(operation, LaplacianSharpening):
        return 4.0, "Sharpens detail finer than"  # the 3 x 3 stencil acts on 2 to 4 px periods
    if isinstance(operation, (NotchFilter, InterferenceRemoval)):
        period = min(1.0 / float(np.hypot(fu, fv)) for fu, fv in operation.centers)
        removes = isinstance(operation, InterferenceRemoval) or operation.kind == "reject"
        action = "Removes" if removes else "Keeps only"
        if len(operation.centers) == 1:
            return period, f"{action} a pattern with period"
        return period, f"{action} patterns down to period"
    return None, ""


def _show_panels(
    image: np.ndarray,
    output: RunOutput,
    operation: FrequencyOperation,
    representation: str,
    settings: FFTSettings,
    *,
    padded: bool,
    nodata: float | None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Draw the overview and detail panels; returns the display mapping used for the result."""
    original = fit_for_display(image, settings.display_max_side)
    lo, hi = percentile_limits(original)
    show_result, show_crop, result_label = _result_display(output, nodata, lo, hi)
    spectrum, filtered, how = _spectra(image, operation, representation)
    gains, extent = _transfer_gains(operation)
    zoom = "" if extent == 0.5 else f", zoomed to ±{extent:g}"
    rows = [
        [
            ("image", "Original", linear_stretch(original, lo, hi)),
            ("spectrum", "Log magnitude spectrum", spectrum),
            ("transfer", f"Transfer function |H|{zoom}", gains),
        ],
        [
            ("image", f"Result ({result_label})", show_result(output.preview)),
            ("spectrum", "Filtered spectrum", filtered),
            (
                "image",
                "Change: result - original (mid-grey = 0)",
                _difference_image(output.preview - original),
            ),
        ],
    ]
    for row in rows:
        for column, (kind, caption, content) in zip(st.columns(3), row, strict=True):
            if kind == "image":
                column.image(content, caption=caption, width="stretch")
            elif kind == "transfer":
                figure = spectrum_panel_figure(
                    content,
                    caption,
                    cmap="viridis",
                    extent=extent,
                    vmax=max(1.0, float(content.max())),
                    colorbar="gain",
                )
                column.pyplot(figure, width="stretch")
                plt.close(figure)
            else:
                figure = spectrum_panel_figure(content, caption)
                column.pyplot(figure, width="stretch")
                plt.close(figure)
    if isinstance(operation, InterferenceRemoval):
        st.caption(
            "Fitted sinusoids: the transfer function and filtered spectrum show notches at the "
            "removed frequencies for reference; the result itself subtracts the fitted noise "
            "with locally optimal weights."
        )
    zoom_note = (
        ""
        if extent == 0.5
        else f" The transfer function is zoomed to ±{extent:g} cycles per pixel to show the "
        "filter's detail; the spectra show the full range."
    )
    st.caption(
        f"Spectra: {how}. Both axes run from -0.5 to 0.5 cycles per pixel at the same "
        f"scale, so a circular filter appears circular whatever the image shape.{zoom_note}"
    )

    st.subheader("Full-resolution detail")
    detail_view(
        image,
        output.read_window,
        key="frequency_detail",
        result_display=show_crop,
        result_label=result_label,
    )
    if not padded:
        st.warning("No padding: look for brightness leaking in from the opposite edges.")
    if isinstance(operation, FilterSpec):
        d, h = radial_profile(operation.response)
        st.subheader("Radial response H(D)")
        st.line_chart(pd.DataFrame({"gain": h}, index=pd.Index(d, name="cycles per pixel")))
    notch_like = isinstance(operation, (NotchFilter, InterferenceRemoval))
    peaks = st.session_state.get("notch_peaks") if notch_like else None
    if peaks:
        _show_peaks(peaks, operation)
    return show_result


def _spectra(image: np.ndarray, operation: FrequencyOperation, representation: str):
    """Square spectrum and filtered-spectrum panels, plus a note on how they were computed.

    The spectrum follows :func:`~ipstudio.frequency.fft_engine.analysis_amplitude`, the rule the
    periodic-noise detector also uses: exact (one FFT of the whole analysis band) up to
    ``WELCH_TILE`` pixels on a side, otherwise averaged over ``WELCH_TILE`` tiles.
    """
    amplitude, how = _amplitude(image, representation)
    filtered = amplitude * np.abs(operation.transfer(amplitude.shape))
    return spectrum_panel(amplitude), spectrum_panel(filtered), how


def _amplitude(image: np.ndarray, representation: str) -> tuple[np.ndarray, str]:
    """Spectrum of the analysis band, by the same rule the periodic-noise detector uses."""
    return analysis_amplitude(image, tile=WELCH_TILE, band=_analysis_band_fn(image, representation))


def _show_input_only(image: np.ndarray, representation: str, settings: FFTSettings) -> None:
    """Show the original and its spectrum when there is nothing to filter.

    Used when notch detection finds no peaks: the spectrum is exactly what the user needs to
    judge the verdict, or to decide to lower the threshold.
    """
    original = fit_for_display(image, settings.display_max_side)
    amplitude, how = _amplitude(image, representation)
    cols = st.columns(3)
    cols[0].image(
        linear_stretch(original, *percentile_limits(original)), caption="Original", width="stretch"
    )
    figure = spectrum_panel_figure(spectrum_panel(amplitude), "Log magnitude spectrum")
    cols[1].pyplot(figure, width="stretch")
    plt.close(figure)
    cols[2].markdown(
        "**Reading the spectrum**\n\n"
        "Periodic noise (detector striping, interference) appears as bright, isolated points "
        "away from the centre, in pairs mirrored through it.\n\n"
        "Lines through the centre are not noise: they come from long straight edges in the "
        "scene, such as roads, bridges and coastlines.\n\n"
        "To look for weaker peaks, lower the detection threshold in the sidebar."
    )
    st.caption(
        f"Spectrum: {how}. Both axes run from -0.5 to 0.5 cycles per pixel at the same scale."
    )


RESULT_LABELS = ("original's display range", "own display range", "equalized")


def _choose_result_display() -> int:
    """Ask how to display the result; returns the index into ``RESULT_DISPLAYS``."""
    choice = st.radio(
        "Result display",
        RESULT_DISPLAYS,
        horizontal=True,
        key="frequency_result_display",
        help="Original's range: the honest comparison, so a result darker or brighter than "
        "the original looks it. Result's own range: stretched by its own percentiles, so its "
        "detail stays readable (for example after high-frequency emphasis with k1 < 1, which "
        "darkens the image). Equalized: histogram equalization of the full-resolution result, "
        "the textbook follow-up to high-frequency emphasis. Display only: saved values are "
        "never changed.",
    )
    return RESULT_DISPLAYS.index(choice)


def _result_display(output: RunOutput, nodata, lo: np.ndarray, hi: np.ndarray):
    """Display mappings of the result (overview, detail crop) and their caption label.

    Stretches follow the image they are drawn from: the overview uses the whole image's
    percentiles and the detail view the crop's own (``None`` there means the original crop's
    range). Equalization is one global mapping from the full-resolution result, used for both.
    """
    index = _choose_result_display()
    if index == 1:
        r_lo, r_hi = percentile_limits(output.preview)
        return (
            lambda data: linear_stretch(data, r_lo, r_hi),
            lambda crop: linear_stretch(crop, *percentile_limits(crop)),
            RESULT_LABELS[1],
        )
    if index == 2:
        mapping = _equalization(output, nodata)
        return mapping.apply, mapping.apply, RESULT_LABELS[2]
    return (lambda data: linear_stretch(data, lo, hi)), None, RESULT_LABELS[0]


def _equalization(output: RunOutput, nodata) -> EqualizationMap:
    """Equalization mapping of the current result, computed once per result."""
    signature = st.session_state.get("frequency_signature")
    cached = st.session_state.get("frequency_equalization")
    if cached is None or cached[0] != signature:
        with st.spinner("Building the equalization mapping from the full-resolution result..."):
            cached = (signature, result_equalization(output, nodata=nodata))
        st.session_state["frequency_equalization"] = cached
    return cached[1]


def _transfer_gains(operation: FrequencyOperation) -> tuple[np.ndarray, float]:
    """Return the transfer panel's true gains and half-width, zoomed where that helps.

    Radial filters zoom to show their cutoff; notch filters zoom to cover their outermost
    notch with a margin. The Laplacian spans the whole spectrum.
    """
    if isinstance(operation, (NotchFilter, InterferenceRemoval)):
        outermost = max(
            float(np.hypot(fu, fv)) + r
            for (fu, fv), r in zip(operation.centers, _notch_radii(operation), strict=True)
        )
        extent = zoom_extent(outermost, margin=1.3)
        return gain_panel(operation.transfer, evaluate=operation.response_at, extent=extent), extent
    if isinstance(operation, FilterSpec):
        radius = operation.cutoff + (operation.width if operation.is_band else 0.0)
    elif isinstance(operation, EmphasisFilter):
        radius = operation.cutoff
    else:
        return gain_panel(operation.transfer), 0.5
    extent = zoom_extent(radius)
    return gain_panel(operation.transfer, operation.response, extent=extent), extent


def _notch_radii(operation: NotchFilter | InterferenceRemoval) -> tuple[float, ...]:
    notch = operation if isinstance(operation, NotchFilter) else operation.notch
    return notch.radii()


def _difference_image(diff: np.ndarray) -> np.ndarray:
    scale = float(np.percentile(np.abs(diff), 99)) or 1.0
    return np.clip(0.5 + 0.5 * diff / scale, 0.0, 1.0)


def _show_downloads(
    selection: Selection,
    output: RunOutput,
    signature: str,
    show_result: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Offer the preview as shown (PNG) and the unaltered full-resolution values (GeoTIFF)."""
    st.subheader("Save output")
    preview = to_uint8(show_result(output.preview))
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
