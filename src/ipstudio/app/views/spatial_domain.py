"""Spatial Domain page: intensity transformations, histogram tools and spatial filters.

Every operation runs through the shared planner (whole image or blocks, as memory allows). Point
operations that need statistics of the whole image (percentile stretch, equalization, CLAHE,
histogram matching) take them from the image first and then apply a fixed mapping block by
block. Gaussian smoothing and high-boost also show their frequency-domain equivalent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import matplotlib.pyplot as plt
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
from ipstudio.core.blocks import BlockOperation
from ipstudio.core.paths import CONFIG_DIR
from ipstudio.core.planning import load_memory_policy
from ipstudio.frequency.presets import load_fft_settings
from ipstudio.io.tiling import TilePair
from ipstudio.spatial.clahe import build_clahe, clahe_operation
from ipstudio.spatial.compare import gaussian_agreement, sigma_to_cutoff
from ipstudio.spatial.enhancement import (
    gamma_correct,
    log_transform,
    point_operation,
    stretch,
)
from ipstudio.spatial.filters import SpatialFilter
from ipstudio.spatial.histogram import (
    array_feed,
    build_equalization,
    build_histogram,
    matching_map,
)
from ipstudio.visualization.display import (
    fit_for_display,
    linear_stretch,
    percentile_limits,
)

INTENSITY = (
    "Contrast stretch",
    "Gamma",
    "Logarithm",
    "Global equalization",
    "CLAHE",
    "Histogram matching",
)
FILTERS = {
    "Box": "box",
    "Gaussian": "gaussian",
    "Median": "median",
    "Bilateral": "bilateral",
    "Laplacian sharpening": "laplacian",
    "Unsharp mask": "unsharp",
    "High-boost": "highboost",
}
#: Largest crop on which the Gaussian is also run in the frequency domain for comparison.
COMPARE_CROP = 1024


@dataclass(frozen=True)
class Plan:
    """A configured operation: the block operation, a signature and how to display it.

    ``unit_output`` means the result is a ``[0, 1]`` display product (intensity
    transformations); otherwise it is in the image's units (filters, histogram matching).
    """

    operation: BlockOperation
    signature: str
    label: str
    unit_output: bool
    spatial_filter: SpatialFilter | None = None


@with_settings_export("Spatial Domain")
def render() -> None:
    """Draw the Spatial Domain page."""
    st.title("Spatial Domain")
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
    plan = _sidebar_controls(selection, source.tile_pair)
    if plan is None:
        return
    output = run(
        plan.signature, selection.raster, plan.operation, policy, settings.display_max_side
    )
    image = selection.raster.data
    _show_summary(image, plan, output)
    show_result = _show_panels(image, plan, output, settings.display_max_side)
    show_downloads(selection, output, plan.signature, show_result, file_stem="spatial")


def _sidebar_controls(selection: Selection, pair: TilePair | None) -> Plan | None:
    """Operation widgets; returns the configured operation (``None`` if it cannot run)."""
    sb = settings_sidebar()
    sb.subheader("Operation")
    group = sb.radio("Group", ["Intensity", "Filters"], horizontal=True)
    image = selection.raster.data
    key = selection.key
    if group == "Filters":
        return _filter_plan(sb, image, key)
    name = sb.selectbox("Type", INTENSITY)
    if name == "Contrast stretch":
        low = sb.slider("Low percentile", 0.0, 10.0, 2.0, 0.5)
        high = sb.slider("High percentile", 90.0, 100.0, 98.0, 0.5)
        lo, hi = percentile_limits(image, low, high, per_band=True)
        return _point(lambda b: stretch(b, lo, hi), f"{key}|stretch|{low}|{high}", name)
    if name == "Gamma":
        gamma = sb.slider(
            "Gamma",
            0.2,
            3.0,
            0.6,
            0.05,
            help="Applied after the 2-98 percentile stretch: below 1 brightens the dark range, "
            "above 1 darkens it; black and white stay fixed.",
        )
        lo, hi = percentile_limits(image, per_band=True)
        return _point(
            lambda b: gamma_correct(stretch(b, lo, hi), gamma), f"{key}|gamma|{gamma}", name
        )
    if name == "Logarithm":
        sb.caption(
            "s = log(1 + r) / log(1 + r_max), from the image's minimum. Suited to values spanning "
            "several orders of magnitude, such as spectra; on a scene, the brightest pixels set "
            "the scale, so most of the image ends up in a narrow, pale band."
        )
        floor = float(np.min(image))
        top = float(np.max(image)) - floor
        return _point(lambda b: log_transform(b - floor, top), f"{key}|log", name)
    if name == "Global equalization":
        data = np.asarray(image)
        bands = 1 if data.ndim == 2 else data.shape[2]
        mapping = build_equalization(array_feed(data), bands, data.dtype)
        return _point(mapping.apply, f"{key}|equalize", name)
    if name == "CLAHE":
        tile = sb.select_slider("Tile (pixels)", [32, 64, 128, 256, 512], value=128)
        clip = sb.slider(
            "Clip limit",
            1.0,
            8.0,
            2.0,
            0.5,
            help="Contrast gain allowed in each tile, as a multiple of the average count per "
            "bin. Low values keep noise in flat areas down; high values approach plain "
            "adaptive equalization. The histograms span the 0.5 to 99.5 percentiles (8-bit "
            "data: 0 to 255), so a few saturated pixels cannot darken the result.",
        )
        data = np.asarray(image)
        planes = [data] if data.ndim == 2 else [data[:, :, b] for b in range(data.shape[2])]
        mappings = [build_clahe(p, tile=tile, clip_limit=clip) for p in planes]
        return Plan(clahe_operation(mappings), f"{key}|clahe|{tile}|{clip}", name, True)
    return _matching_plan(sb, selection, pair)


def _point(func: Callable[[np.ndarray], np.ndarray], signature: str, label: str) -> Plan:
    return Plan(point_operation(func, label), signature, label, unit_output=True)


def _matching_plan(sb, selection: Selection, pair: TilePair | None) -> Plan | None:
    """Histogram matching of a single band onto one MS band of the tile pair."""
    data = np.asarray(selection.raster.data)
    if pair is None or data.ndim != 2:
        st.info(
            "Histogram matching needs a satellite tile pair and a single-band component: it "
            "gives the PAN (or one band) the value distribution of a chosen MS band, as "
            "pan-sharpening does before injecting PAN detail."
        )
        return None
    # A band matched to itself is unchanged, so the chosen band is not offered as reference.
    references = [b for b in pair.ms.band_names if b != selection.ms_band]
    if not references:
        st.info("The MS image has no other band to match to.")
        return None
    reference_name = sb.selectbox("Reference MS band", references)
    robust = sb.checkbox(
        "Robust (ignore 0.5% tails)",
        value=True,
        help="Clamp the quantiles to 0.5 to 99.5 percent, so that a few saturated or specular "
        "pixels cannot stretch the mapping.",
    )
    reference = np.asarray(pair.ms.band(reference_name))
    mapping = matching_map(
        build_histogram(array_feed(data), 1, data.dtype),
        build_histogram(array_feed(reference), 1, reference.dtype),
        tails=0.5 if robust else 0.0,
    )
    signature = f"{selection.key}|match|{reference_name}|{robust}"
    return Plan(
        point_operation(mapping.apply, "histogram_matching"),
        signature,
        f"Histogram matching to MS {reference_name}",
        unit_output=False,
    )


def _filter_plan(sb, image: np.ndarray, key: str) -> Plan:
    name = sb.selectbox("Type", list(FILTERS))
    kind = FILTERS[name]
    spread = float(np.subtract(*percentile_limits(image)[::-1]).max()) or 1.0
    if kind in ("box", "median"):
        size = sb.select_slider("Window (pixels)", [3, 5, 7, 9, 11, 15], value=3)
        spec = SpatialFilter(kind, size=size)
    elif kind == "gaussian":
        spec = SpatialFilter(kind, sigma=sb.slider("Sigma (pixels)", 0.5, 16.0, 2.0, 0.5))
    elif kind == "bilateral":
        sigma = sb.slider("Spatial sigma (pixels)", 1.0, 8.0, 2.0, 0.5)
        percent = sb.slider(
            "Range sigma (% of the 2-98 spread)",
            1.0,
            50.0,
            10.0,
            1.0,
            help="Neighbours whose value differs by much more than this are not averaged in: "
            "edges larger than it survive, smaller variations are smoothed.",
        )
        spec = SpatialFilter(kind, sigma=sigma, sigma_range=spread * percent / 100.0)
    elif kind == "laplacian":
        amount = sb.slider("Amount c", 0.0, 2.0, 0.5, 0.05)
        neighbours = sb.radio("Stencil", [4, 8], horizontal=True)
        spec = SpatialFilter(kind, amount=amount, neighbours=neighbours)
    elif kind == "unsharp":
        sigma = sb.slider("Sigma (pixels)", 0.5, 16.0, 2.0, 0.5)
        spec = SpatialFilter(kind, sigma=sigma, amount=sb.slider("Amount k", 0.0, 3.0, 1.0, 0.1))
    else:
        sigma = sb.slider("Sigma (pixels)", 0.5, 16.0, 2.0, 0.5)
        spec = SpatialFilter(kind, sigma=sigma, amount=sb.slider("Boost A", 1.0, 5.0, 2.0, 0.1))
    return Plan(spec.operation(), f"{key}|{spec!r}", name, False, spec)


def _show_summary(image: np.ndarray, plan: Plan, output) -> None:
    height, width = image.shape[:2]
    cols = st.columns(4)
    cols[0].metric("Image size", f"{width} x {height}")
    cols[1].metric(
        "Reach (halo)",
        f"{plan.operation.halo} px",
        help="How far a result pixel looks into its neighbourhood; blocks overlap by this.",
    )
    spec = plan.spatial_filter
    if spec is not None and spec.kind in ("gaussian", "unsharp", "highboost"):
        cols[2].metric(
            "Frequency equivalent D0",
            f"{sigma_to_cutoff(spec.sigma):.4f}",
            help="A spatial Gaussian of width sigma is the frequency Gaussian with "
            "D0 = 1 / (2 pi sigma) cycles per pixel.",
        )
        crop = _centre_crop(np.asarray(image), COMPARE_CROP)
        band = crop if crop.ndim == 2 else crop[:, :, 0]
        agreement = gaussian_agreement(band.astype(np.float64), spec.sigma)
        cols[3].metric(
            "Spatial vs frequency",
            f"{agreement:.1e}",
            help="Largest difference between this Gaussian computed by convolution and by the "
            "FFT, relative to the value range, on a central crop of at most "
            f"{COMPARE_CROP} px. The remainder is the kernel's truncation at 4 sigma.",
        )
    st.caption(f"{plan.label}: processed as {output.plan.summary} in {output.seconds:.1f} s.")


def _centre_crop(image: np.ndarray, side: int) -> np.ndarray:
    height, width = image.shape[:2]
    top, left = max(0, (height - side) // 2), max(0, (width - side) // 2)
    return image[top : top + side, left : left + side]


def _show_panels(image: np.ndarray, plan: Plan, output, max_side: int):
    """Original, result and change or histograms; then the full-resolution detail view."""
    original = fit_for_display(image, max_side)
    lo, hi = percentile_limits(original)
    baseline, change_label = None, "mid-grey = 0"
    if plan.unit_output:
        show_result = _unit
        detail = _unit
        result_caption = "Result"
        # A [0, 1] display product is compared with the original as displayed, not with its
        # raw values (which differ in units and would make the change a negative of the image).
        baseline = _fixed_stretch(lo, hi)
        change_label = "against the original as displayed; mid-grey = 0"
    elif plan.spatial_filter is not None:
        show_result = _fixed_stretch(lo, hi)
        detail = None  # the crop's own range, shared with the original crop
        result_caption = "Result (original's display range)"
    else:  # histogram matching: different units, own range
        r_lo, r_hi = percentile_limits(output.preview)
        show_result = _fixed_stretch(r_lo, r_hi)
        detail = _own_stretch
        result_caption = "Result (own display range)"
    cols = st.columns(3)
    cols[0].image(linear_stretch(original, lo, hi), caption="Original", width="stretch")
    cols[1].image(show_result(output.preview), caption=result_caption, width="stretch")
    if plan.spatial_filter is not None:
        cols[2].image(
            difference_image(output.preview - original),
            caption="Change: result - original (mid-grey = 0)",
            width="stretch",
        )
    else:
        figure = _histograms(original, output.preview, plan.unit_output)
        cols[2].pyplot(figure, width="stretch")
        plt.close(figure)
    st.subheader("Full-resolution detail")
    detail_view(
        image,
        output.read_window,
        key="spatial_detail",
        result_display=detail,
        result_label="as shown above" if detail is not None else "original's display range",
        change_baseline=baseline,
        change_label=change_label,
    )
    return show_result


def _unit(data: np.ndarray) -> np.ndarray:
    return np.clip(data, 0.0, 1.0)


def _fixed_stretch(lo: np.ndarray, hi: np.ndarray):
    return lambda data: linear_stretch(data, lo, hi)


def _own_stretch(data: np.ndarray) -> np.ndarray:
    return linear_stretch(data, *percentile_limits(data))


def _histograms(original: np.ndarray, result: np.ndarray, unit_output: bool):
    """Histogram of the original (display preview) and of the result, bands pooled.

    Each axis spans the 0.1 to 99.9 percentiles (the full ``[0, 1]`` for display products), so
    a few extreme pixels of 12 or 16-bit data do not squeeze the bulk of the histogram.
    """
    fig, axes = plt.subplots(2, 1, figsize=(4.2, 4.2), layout="constrained")
    panels = (
        (axes[0], np.ravel(original), False, "#888888", "Original values (preview)"),
        (axes[1], np.ravel(result), unit_output, "#c0392b", "Result values (preview)"),
    )
    for ax, values, unit, colour, title in panels:
        span = (0.0, 1.0) if unit else tuple(np.percentile(values, [0.1, 99.9]))
        ax.hist(values, bins=128, range=span, color=colour)
        ax.set_title(title + (", 0 to 1" if unit else ", 0.1 to 99.9 percentile"), fontsize=9)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
    return fig
