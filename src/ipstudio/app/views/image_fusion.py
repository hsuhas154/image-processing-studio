"""Image Fusion page: combine two images of one scene, and see what each method loses.

Two kinds of pair:

* **two focus settings**: the chosen component is turned into two images, each sharp where the
  other is blurred. The sharp scene is known, so the result is scored against it.
* **two bands**: two bands of one product (red and near infrared by default), each scaled by its
  spread. There is no right answer; the page measures what each band contributed.

Every method runs on the same pair with the same settings, for the table under the images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from ipstudio.app.components import (
    ImageSource,
    select_image_source,
    settings_sidebar,
    with_settings_export,
)
from ipstudio.app.processing import Selection, choose_component, component_options
from ipstudio.evaluation.fusion_metrics import edge_transfer, information_transfer
from ipstudio.evaluation.image_quality import psnr, ssim
from ipstudio.features.edges import scaled_bands
from ipstudio.fusion.methods import BEST_WINDOW, METHODS, fuse, is_wavelet, rule_of
from ipstudio.fusion.pairs import multifocus_pair
from ipstudio.fusion.pca_fusion import pca_weights
from ipstudio.fusion.wavelet_fusion import selection_maps
from ipstudio.io.image_io import encode_image
from ipstudio.visualization.display import linear_stretch, percentile_limits, to_uint8

MODES = ("Two focus settings (sharp scene known)", "Two bands (no reference)")
LAYOUT_NAMES = {"patches": "Irregular patches", "halves": "Left and right halves"}
WINDOWS = (1, 3, 5, 7, 9, 13)
#: Side, in pixels, of the zoomed crop.
ZOOM = 96


@dataclass(frozen=True)
class Pair:
    """The two images to fuse, their names, the sharp scene if known, and a cache key."""

    images: tuple[np.ndarray, np.ndarray]
    names: tuple[str, str]
    truth: np.ndarray | None
    key: str


@with_settings_export("Image Fusion")
def render() -> None:
    """Draw the Image Fusion page."""
    st.title("Image Fusion")
    source = select_image_source()
    if source is None:
        st.info("Choose a satellite tile pair or upload an image in the sidebar.")
        return
    sb = settings_sidebar()
    mode = sb.radio("Image pair", MODES)
    pair = _focus_pair(source) if mode == MODES[0] else _band_pair(source)
    if pair is None:
        return
    sb.subheader("Fusion")
    method = sb.selectbox("Method", METHODS, index=len(METHODS) - 1)
    levels, window = 4, None
    if is_wavelet(method):
        levels = sb.select_slider("Levels", options=(1, 2, 3, 4, 5), value=4)
        if rule_of(method) == "energy":
            best = BEST_WINDOW[method.split(",")[0]]
            window = sb.select_slider("Energy window (coefficients)", options=WINDOWS, value=best)
    results = _fuse_all(pair.key, pair.images, levels, {method: window} if window else {})
    fused = results[method]
    _headline(pair, fused)
    _pictures(pair, fused, method, levels, window)
    _zoom(pair, fused)
    _comparison(pair, results, method, levels)
    st.download_button(
        "Fused image (PNG)",
        encode_image(to_uint8(_shown(fused, _limits(pair))), ".png"),
        file_name="fused.png",
        mime="image/png",
    )


def _central(image: np.ndarray, side: int) -> np.ndarray:
    top, left = (max((s - side) // 2, 0) for s in image.shape[:2])
    return image[top : top + side, left : left + side]


def _region() -> int:
    return settings_sidebar().select_slider("Region (pixels)", options=(256, 512, 1024), value=512)


def _focus_pair(source: ImageSource) -> Pair | None:
    """Make a multi-focus pair from the chosen component."""
    selection = (
        choose_component(source.tile_pair, source.label)
        if source.tile_pair is not None
        else Selection(source.label, source.image)
    )
    sb = settings_sidebar()
    side = _region()
    blur = sb.select_slider(
        "Blur of the soft part (px)", options=(0.5, 1.0, 2.0, 3.0, 4.0), value=2.0
    )
    layout = sb.selectbox("Sharp regions", list(LAYOUT_NAMES), format_func=LAYOUT_NAMES.get)
    noise = sb.select_slider(
        "Noise (% of the spread)", options=(0.0, 0.5, 1.0, 2.0, 3.0, 5.0), value=0.0
    )
    scene = _central(np.asarray(selection.raster.data, dtype=np.float64), side)
    low, high = percentile_limits(scene)
    sigma = noise / 100.0 * float(np.max(high - low))
    name = selection.key.replace("|", ", ")
    made = multifocus_pair(scene, blur=blur, layout=layout, noise=sigma)
    st.caption(
        f"{name}: central {scene.shape[1]} x {scene.shape[0]} pixels, made into two "
        f"images. Each is sharp where the other is blurred by {blur:g} px"
        + (f", with independent noise of {sigma:.1f} added to both." if noise else ".")
    )
    return Pair(
        (made.first, made.second),
        ("First image", "Second image"),
        made.truth,
        f"{selection.key}|{side}|focus|{blur}|{layout}|{noise}",
    )


def _single_bands(source: ImageSource) -> dict[str, Selection]:
    """Every single-band image of the source, by name."""
    if source.tile_pair is not None:
        options = component_options(source.tile_pair, source.label)
        return {n: s for n, s in options.items() if np.ndim(s.raster.data) == 2}
    raster = source.image
    if raster.n_bands < 2:
        return {}
    return {
        name: Selection(f"{source.label}|{name}", raster.select([name]))
        for name in raster.band_names
    }


def _starting_with(names: list[str], band: str) -> int:
    """Index of the menu entry naming ``band``, or the first one."""
    return next((k for k, n in enumerate(names) if n.split(": ")[-1] == band), 0)


def _band_pair(source: ImageSource) -> Pair | None:
    """Let the user pick two bands on one grid."""
    bands = _single_bands(source)
    if not bands:
        st.info("This image has one band. Choose a tile pair, or upload one with several bands.")
        return None
    sb = settings_sidebar()
    names = list(bands)
    first = sb.selectbox("First band", names, index=_starting_with(names, "red"))
    shape = np.shape(bands[first].raster.data)
    partners = [n for n in names if n != first and np.shape(bands[n].raster.data) == shape]
    if not partners:
        st.info("No other band has this pixel size. Choose another first band.")
        return None
    second = sb.selectbox("Second band", partners, index=_starting_with(partners, "nir"))
    side = _region()
    stacked = np.dstack(
        [
            _central(np.asarray(bands[n].raster.data, dtype=np.float64), side)
            for n in (first, second)
        ]
    )
    scaled = scaled_bands(stacked)
    images = (scaled[:, :, 0], scaled[:, :, 1])
    alike = np.corrcoef(images[0].ravel(), images[1].ravel())[0, 1]
    st.caption(
        f"{source.label}: central {scaled.shape[1]} x {scaled.shape[0]} pixels of two bands, each "
        f"scaled by its spread so that neither dominates. Their correlation is {alike:+.2f}."
    )
    return Pair(images, (first, second), None, f"{source.label}|{side}|bands|{first}|{second}")


@st.cache_data(max_entries=4, show_spinner="Fusing...")
def _fuse_all(
    key: str, _images: tuple[np.ndarray, np.ndarray], levels: int, windows: dict[str, int]
) -> dict[str, np.ndarray]:
    """Fuse with every method; ``windows`` overrides the best energy window of some."""
    return {m: fuse(_images, m, levels=levels, window=windows.get(m)) for m in METHODS}


def _limits(pair: Pair) -> tuple[np.ndarray, np.ndarray]:
    """One display range for every image of the pair, so that they can be compared."""
    if pair.truth is not None:
        return percentile_limits(pair.truth, per_band=True)
    return percentile_limits(np.dstack(pair.images))


def _shown(image: np.ndarray, limits: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Stretch for display; more or fewer than three bands are shown as their mean."""
    if image.ndim == 3:
        stretched = linear_stretch(image, *limits)
        return stretched if image.shape[2] == 3 else stretched.mean(axis=2)
    return linear_stretch(image, limits[0][:1], limits[1][:1])


def _headline(pair: Pair, fused: np.ndarray) -> None:
    cols = st.columns(4)
    if pair.truth is not None:
        value, inputs = psnr(pair.truth, fused), [psnr(pair.truth, i) for i in pair.images]
        cols[0].metric("PSNR", f"{value:.1f} dB", f"{value - max(inputs):+.1f} dB vs better input")
        likeness = ssim(pair.truth, fused)
        before = max(ssim(pair.truth, i) for i in pair.images)
        cols[1].metric("SSIM", f"{likeness:.4f}", f"{likeness - before:+.4f}")
        rest = cols[2:]
    else:
        for col, image, name in zip(cols, pair.images, pair.names, strict=False):
            col.metric(
                f"Edges kept of {name.split(': ')[-1]}",
                f"{edge_transfer([image], fused):.3f}",
                help="Edge transfer from this band alone. 0.975 is a perfect copy.",
            )
        rest = cols[2:]
    rest[0].metric(
        "Edge transfer Q(AB/F)",
        f"{edge_transfer(pair.images, fused):.3f}",
        help="Share of both inputs' edges found in the result (Xydeas and Petrovic). Its maximum "
        "is 0.975, and it cannot get there when the inputs disagree: no result can hold "
        "both a sharp and a blurred version of one edge.",
    )
    rest[1].metric(
        "Information transfer",
        f"{information_transfer(pair.images, fused):.3f}",
        help="Normalized mutual information with both inputs, 2 at most. It favours averages, "
        "which resemble both inputs a little everywhere.",
    )


def _pictures(pair: Pair, fused: np.ndarray, method: str, levels: int, window: int | None) -> None:
    limits = _limits(pair)
    panels = [
        (pair.names[0], _shown(pair.images[0], limits)),
        (pair.names[1], _shown(pair.images[1], limits)),
        (f"Fused: {method}", _shown(fused, limits)),
    ]
    if pair.truth is not None:
        error = fused - pair.truth
        error = error if error.ndim == 2 else error.mean(axis=2)
        # The same scale for every method: what averaging leaves behind.
        scale = float(np.percentile(np.abs(np.mean(pair.images, axis=0) - pair.truth), 99)) or 1.0
        panels.append(
            (
                f"Error (mid-grey 0; black and white ±{scale:.0f})",
                np.clip(0.5 + error / scale / 2, 0, 1),
            )
        )
    elif method.startswith("a trous"):
        settings = {"levels": levels, "rule": rule_of(method)}
        choice = selection_maps(pair.images, **settings, window=window or BEST_WINDOW["a trous"])[0]
        panels.append(
            (f"Finest detail from: {pair.names[0]} (black), {pair.names[1]} (white)", choice * 1.0)
        )
    cols = st.columns(len(panels))
    for col, (caption, image) in zip(cols, panels, strict=True):
        col.image(image, caption=caption, clamp=True, width="stretch")
    if method == "PCA weights":
        first, second = pca_weights(pair.images)
        st.caption(
            f"PCA weights for the whole image: {first:.3f} for {pair.names[0]}, {second:.3f} for "
            f"{pair.names[1]}."
        )


def _zoom(pair: Pair, fused: np.ndarray) -> None:
    """Show the same small crop of every image, enlarged."""
    st.subheader("Zoom")
    height, width = fused.shape[:2]
    side = min(ZOOM, height, width)
    cols = st.columns(2)
    left = cols[0].slider("Column", 0, max(width - side, 1), (width - side) // 2)
    top = cols[1].slider("Row", 0, max(height - side, 1), (height - side) // 2)
    limits = _limits(pair)
    panels = [(pair.names[0], pair.images[0]), (pair.names[1], pair.images[1]), ("Fused", fused)]
    if pair.truth is not None:
        panels.append(("Sharp scene", pair.truth))
    cols = st.columns(len(panels))
    for col, (caption, image) in zip(cols, panels, strict=True):
        crop = _shown(image[top : top + side, left : left + side], limits)
        big = np.repeat(np.repeat(crop, 5, axis=0), 5, axis=1)
        col.image(big, caption=f"{caption}, {side} x {side} px", clamp=True, width="stretch")


def _comparison(pair: Pair, results: dict[str, np.ndarray], method: str, levels: int) -> None:
    """Score every method on this pair."""
    st.subheader("All methods on this pair")
    rows = []
    for name, fused in results.items():
        row = {"method": name + (" (shown)" if name == method else "")}
        if pair.truth is not None:
            row |= {"PSNR (dB)": psnr(pair.truth, fused), "SSIM": ssim(pair.truth, fused)}
        else:
            for image, band in zip(pair.images, pair.names, strict=True):
                row[f"edges of {band.split(': ')[-1]}"] = edge_transfer([image], fused)
        row["Q(AB/F)"] = edge_transfer(pair.images, fused)
        row["information"] = information_transfer(pair.images, fused)
        rows.append(row)
    table = pd.DataFrame(rows)
    formats = {c: "%.2f" if "dB" in c else "%.3f" for c in table.columns if c != "method"}
    if "SSIM" in formats:
        formats["SSIM"] = "%.4f"
    st.dataframe(
        table,
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(format=f) for c, f in formats.items()},
    )
    note = (
        f"Wavelet methods use {levels} level{'s' if levels > 1 else ''}. The energy rules use the "
        "window that is best on average for each transform"
    )
    if rule_of(method) == "energy":
        note += ", except the method shown, which uses the one set in the sidebar"
    st.caption(note + ".")
