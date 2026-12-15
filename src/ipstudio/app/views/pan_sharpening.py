"""Pan-Sharpening page: give the MS image the PAN's detail, and check what it cost in colour.

The page works on satellite tile pairs, in reflectance. The blur between the two images is
measured on the tile (:func:`~ipstudio.fusion.resolution.estimate_blur`) and used everywhere: by
the MTF-matched methods, and to degrade the pair for the test with a known answer.

* **Full resolution**: the real product. No reference exists; QNR, detail and consistency check
  what can be checked.
* **Reduced resolution** (Wald's protocol): the pair is degraded by its resolution ratio and
  sharpened, so the result can be compared with the original MS image.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

from ipstudio.app.components import select_image_source, settings_sidebar, with_settings_export
from ipstudio.core.types import Raster
from ipstudio.evaluation.wald import (
    ReducedPair,
    evaluate_full,
    evaluate_reduced,
    ndvi,
    reduce_pair,
)
from ipstudio.fusion.pansharpening import METHODS, pansharpen
from ipstudio.fusion.resolution import Geometry, estimate_blur, nyquist_gain
from ipstudio.io.image_io import encode_image
from ipstudio.io.metadata import reflectance
from ipstudio.io.raster_io import geotiff_bytes
from ipstudio.io.tiling import TilePair
from ipstudio.visualization.display import linear_stretch, percentile_limits, to_uint8

PLAIN = "Interpolated MS"
DEFAULT = "MTF filter, regression"
SCALES = ("Full resolution (the product)", "Reduced resolution (answer known)")
#: Band combinations by name; a sensor offers those whose bands it has.
COMPOSITES = {
    "True colour": ("red", "green", "blue"),
    "False colour (vegetation red)": ("nir", "red", "green"),
    "Short-wave infrared": ("swir1", "nir", "red"),
    "Infrared (no true colour)": ("swir1", "nir_narrow", "red_edge1"),
}
#: What the colours of the composites that use invisible bands stand for.
MEANINGS = {
    "False colour (vegetation red)": "Vegetation reflects near infrared strongly, so it is red.",
    "Short-wave infrared": "Vegetation is green; buildings and bare ground are magenta.",
    "Infrared (no true colour)": "Vegetation is green; buildings and bare ground are magenta. "
    "Sentinel-2's visible bands already have 10 m pixels: they are part of the PAN used here, and "
    "only its 20 m bands, all beyond visible red, need sharpening.",
}
NDVI = "NDVI"
#: Methods scored at once; each holds a few copies of the sharpened tile.
SCORING_THREADS = 6
#: Side, in PAN pixels, of the zoomed crop.
ZOOM = 128


@dataclass(frozen=True)
class Scene:
    """A tile pair in reflectance, its measured geometry and the degraded pair."""

    pan: np.ndarray
    ms: np.ndarray
    bands: tuple[str, ...]
    geometry: Geometry
    explained: float
    at_limit: bool
    reduced: ReducedPair

    def inputs(self, reduced: bool) -> tuple[np.ndarray, np.ndarray, Geometry]:
        """PAN, MS and geometry of one of the two scales."""
        if reduced:
            return self.reduced.pan, self.reduced.ms, self.reduced.geometry
        return self.pan, self.ms, self.geometry


@with_settings_export("Pan-Sharpening")
def render() -> None:
    """Draw the Pan-Sharpening page."""
    st.title("Pan-Sharpening")
    source = select_image_source()
    if source is None or source.tile_pair is None:
        st.info(
            "Pan-sharpening needs a PAN and an MS image of the same ground. Choose a satellite "
            "tile pair in the sidebar."
        )
        return
    scene = _scene(source.label, source.tile_pair)
    sb = settings_sidebar()
    sb.subheader("Sharpening")
    method = sb.selectbox("Method", list(METHODS), index=list(METHODS).index(DEFAULT))
    strength = 1.0
    if method != PLAIN:
        strength = sb.slider(
            "Strength of the detail",
            0.0,
            1.5,
            1.0,
            0.05,
            help="1 is the method as published; 0 adds no PAN detail.",
        )
    sb.subheader("View")
    reduced = sb.radio("Scale", SCALES) == SCALES[1]
    display = sb.selectbox("Show as", _displays(scene.bands))

    _describe(scene, reduced)
    fused = _sharpen(source.label, scene, method, strength, reduced)
    plain = _sharpen(source.label, scene, PLAIN, 1.0, reduced)
    _headline(scene, fused, plain, reduced)
    _pictures(scene, fused, plain, method, display, reduced)
    _zoom(scene, fused, plain, method, display, reduced)
    _comparison(source.label, scene, method if strength == 1 else None)
    _downloads(source.tile_pair, scene, fused, plain, display, reduced)


def _displays(bands: tuple[str, ...]) -> list[str]:
    names = [name for name, wanted in COMPOSITES.items() if set(wanted) <= set(bands)]
    if {"red", "nir"} <= set(bands):
        names.append(NDVI)
    return names + [f"Band: {b}" for b in bands]


@st.cache_resource(max_entries=2, show_spinner="Measuring the blur between PAN and MS...")
def _scene(label: str, _pair: TilePair) -> Scene:
    pan, ms = np.squeeze(reflectance(_pair.pan)), reflectance(_pair.ms)
    offset = _pair.ms_center_offset_pan_px
    blur = estimate_blur(pan, ms, _pair.ratio, offset)
    geometry = Geometry(_pair.ratio, offset, blur.sigma)
    return Scene(
        pan,
        ms,
        tuple(_pair.ms.band_names),
        geometry,
        blur.explained,
        blur.at_limit,
        reduce_pair(pan, ms, geometry),
    )


def _run(scene: Scene, method: str, strength: float, reduced: bool) -> np.ndarray:
    """Sharpen; overshoot below zero beside bright edges is set to 0, as in the pipeline.

    A negative reflectance does not exist, and an NDVI made from one is nonsense.
    """
    pan, ms, geometry = scene.inputs(reduced)
    return np.maximum(pansharpen(pan, ms, geometry, method, strength=strength), 0.0)


@st.cache_data(max_entries=6, show_spinner="Sharpening...")
def _sharpen(label: str, _scene: Scene, method: str, strength: float, reduced: bool) -> np.ndarray:
    return _run(_scene, method, strength, reduced)


@st.cache_data(max_entries=4, show_spinner="Scoring every method at both scales...")
def _score_all(label: str, _scene: Scene) -> pd.DataFrame:
    """Every method at strength 1, a few at a time (NumPy lets threads run side by side)."""

    def score(method: str) -> dict[str, object]:
        small, large = (_run(_scene, method, 1.0, reduced) for reduced in (True, False))
        return {
            "method": method,
            **evaluate_reduced(_scene.reduced, small, _scene.bands),
            **evaluate_full(_scene.pan, _scene.ms, large, _scene.geometry),
        }

    with ThreadPoolExecutor(SCORING_THREADS) as pool:
        return pd.DataFrame(pool.map(score, METHODS))


def _describe(scene: Scene, reduced: bool) -> None:
    ratio, sigma = scene.geometry.ratio, scene.geometry.sigma
    height, width = scene.pan.shape
    text = (
        f"PAN {width} x {height} pixels, {len(scene.bands)} MS bands of "
        f"{width // ratio} x {height // ratio}. Measured on this tile, the MS image is the PAN "
        f"blurred by {sigma:.2f} PAN pixels and sampled every {ratio}: contrast of the finest "
        f"detail the MS grid can hold is {nyquist_gain(sigma, ratio):.3f}. The MS bands together "
        f"explain {100 * scene.explained:.1f}% of the degraded PAN."
    )
    if reduced:
        small = scene.reduced.pan.shape
        text += (
            f" Here both images are degraded by {ratio} with that same blur, the PAN to "
            f"{small[1]} x {small[0]}, and the original MS image is the right answer."
        )
    st.caption(text)
    if scene.at_limit:
        st.warning("The blur could not be determined on this tile; the closest limit is used.")


def _headline(scene: Scene, fused: np.ndarray, plain: np.ndarray, reduced: bool) -> None:
    """Scores of the result shown, against plain interpolation."""
    if reduced:
        now, before = (evaluate_reduced(scene.reduced, x, scene.bands) for x in (fused, plain))
        shown = (
            (
                "ERGAS",
                "ERGAS (error)",
                "%.2f",
                "inverse",
                "Relative error of all bands; 0 is best.",
            ),
            ("SAM", "SAM (colour)", "%.2f°", "inverse", "Mean spectral angle; 0 is best."),
            ("Q", "Q index", "%.3f", "normal", "Local agreement with the answer; 1 is best."),
            ("sCC", "Detail", "%.3f", "normal", "Correlation of fine detail with the answer's."),
        )
    else:
        pair = (scene.pan, scene.ms)
        now, before = (evaluate_full(*pair, x, scene.geometry) for x in (fused, plain))
        shown = (
            (
                "QNR",
                "QNR",
                "%.3f",
                "normal",
                "1 is best, but doing nothing scores well: read it together with the detail.",
            ),
            ("detail", "Detail", "%.3f", "normal", "Correlation of fine detail with the PAN's."),
            (
                "consistency",
                "Consistency (ERGAS)",
                "%.2f",
                "inverse",
                "Degrade the result and compare with the delivered MS image; 0 is best.",
            ),
            ("D_lambda", "Band relations (D λ)", "%.3f", "inverse", "Change between bands."),
        )
    for col, (key, label, fmt, colour, text) in zip(st.columns(4), shown, strict=True):
        change = now[key] - before[key]
        col.metric(
            label,
            fmt % now[key],
            f"{change:+.3f} vs interpolated" if abs(change) >= 5e-4 else None,
            delta_color=colour,
            help=text,
        )


def _picture(image: np.ndarray, like: np.ndarray, bands: tuple[str, ...], name: str) -> np.ndarray:
    """One of the menu's views of a band stack, stretched to the range of ``like``."""
    if name == NDVI:
        return matplotlib.colormaps["RdYlGn"](ndvi(image, bands) / 2 + 0.5)[:, :, :3]
    chosen = COMPOSITES.get(name) or (name.removeprefix("Band: "),)
    index = [bands.index(b) for b in chosen]
    stretched = linear_stretch(
        image[:, :, index], *percentile_limits(like[:, :, index], per_band=True)
    )
    return stretched if len(index) == 3 else stretched[:, :, 0]


def _grey(pan: np.ndarray) -> np.ndarray:
    return linear_stretch(pan, *percentile_limits(pan))


def _signed(change: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(0.5 + change / scale / 2, 0.0, 1.0)


def _pictures(
    scene: Scene,
    fused: np.ndarray,
    plain: np.ndarray,
    method: str,
    display: str,
    reduced: bool,
) -> None:
    pan = scene.inputs(reduced)[0]
    like = scene.ms
    panels = [
        ("PAN" + (", degraded" if reduced else ""), _grey(pan)),
        ("MS, interpolated", _picture(plain, like, scene.bands, display)),
        (method, _picture(fused, like, scene.bands, display)),
    ]
    if reduced:
        truth = scene.reduced.reference
        panels.append(("Answer: the original MS", _picture(truth, like, scene.bands, display)))
        # One scale for every method: the error of plain interpolation.
        scale = float(np.percentile(np.abs((plain - truth).mean(axis=2)), 99)) or 1.0
        panels.append(
            (
                f"Error, mean of the bands (mid-grey 0; black and white ±{scale:.3f})",
                _signed((fused - truth).mean(axis=2), scale),
            )
        )
    else:
        change = (fused - plain).mean(axis=2)
        scale = float(np.percentile(np.abs(change), 99))
        about = f"mid-grey 0; black and white ±{scale:.3f}" if scale > 0 else "none"
        panels.append((f"Detail added, mean of the bands ({about})", _signed(change, scale or 1.0)))
    for col, (caption, image) in zip(st.columns(len(panels)), panels, strict=True):
        col.image(image, caption=caption, clamp=True, width="stretch")
    if display == NDVI:
        st.caption("NDVI from red (-1) through yellow (0) to green (+1), on one fixed scale.")
    elif display in MEANINGS:
        red, green, blue = COMPOSITES[display]
        st.caption(
            f"These are not natural colours. The band '{red}' is shown as red, '{green}' as green "
            f"and '{blue}' as blue, each stretched to its own range. {MEANINGS[display]}"
        )


def _zoom(
    scene: Scene,
    fused: np.ndarray,
    plain: np.ndarray,
    method: str,
    display: str,
    reduced: bool,
) -> None:
    """Show the same small crop of every image, enlarged without smoothing."""
    st.subheader("Zoom")
    pan, ms, geometry = scene.inputs(reduced)
    ratio = geometry.ratio
    height, width = pan.shape
    side = min(ZOOM // (2 if reduced else 1), height, width)
    side -= side % ratio
    cols = st.columns(2)
    where = "reduced" if reduced else "full"
    left = cols[0].slider(
        "Column", 0, max(width - side, ratio), _snap((width - side) // 2, ratio), ratio,
        key=f"zoom_column_{where}_{width}",
    )  # fmt: skip
    top = cols[1].slider(
        "Row", 0, max(height - side, ratio), _snap((height - side) // 2, ratio), ratio,
        key=f"zoom_row_{where}_{height}",
    )  # fmt: skip
    cut = (slice(top, top + side), slice(left, left + side))
    blocks = tuple(slice(s.start // ratio, s.stop // ratio) for s in cut)

    def view(image: np.ndarray) -> np.ndarray:
        return _picture(image, scene.ms, scene.bands, display)

    delivered = view(ms)[blocks]
    panels = [
        ("PAN", _grey(pan)[cut]),
        ("MS pixels", delivered.repeat(ratio, axis=0).repeat(ratio, axis=1)),
        ("MS, interpolated", view(plain)[cut]),
        (method, view(fused)[cut]),
    ]
    if reduced:
        panels.append(("Answer", view(scene.reduced.reference)[cut]))
    grow = max(1, 512 // side)
    for col, (caption, image) in zip(st.columns(len(panels)), panels, strict=True):
        big = image.repeat(grow, axis=0).repeat(grow, axis=1)
        col.image(big, caption=f"{caption}, {side} x {side} px", clamp=True, width="stretch")


def _snap(value: int, step: int) -> int:
    return value - value % step


def _comparison(label: str, scene: Scene, shown: str | None) -> None:
    """Score every method on this tile, at both scales.

    ``shown`` marks the row that matches the pictures; none does at a strength other than 1.
    """
    st.subheader("All methods on this tile")
    table = _score_all(label, scene).copy()
    table["method"] = [m + (" (shown)" if m == shown else "") for m in table["method"]]
    reduced = ["method", "ERGAS", "SAM", "Q", "sCC", "PSNR", "SSIM", "NDVI error"]
    full = ["method", "QNR", "detail", "consistency", "D_lambda", "D_s"]
    if table["NDVI error"].isna().all():
        reduced.remove("NDVI error")
    digits = {"ERGAS": "%.2f", "SAM": "%.2f", "PSNR": "%.1f", "consistency": "%.2f"}
    names = {
        "ERGAS": "ERGAS (low)",
        "SAM": "SAM, degrees (low)",
        "sCC": "detail",
        "PSNR": "PSNR (dB)",
        "NDVI error": "NDVI error (low)",
        "consistency": "consistency (low)",
        "D_lambda": "D λ (low)",
        "D_s": "D s (low)",
    }
    for title, columns in (
        ("**Reduced resolution, against the original MS image**", reduced),
        ("**Full resolution, no reference**", full),
    ):
        st.markdown(title)
        st.dataframe(
            table[columns],
            hide_index=True,
            column_config={
                c: st.column_config.NumberColumn(names.get(c, c), format=digits.get(c, "%.3f"))
                for c in columns
                if c != "method"
            },
            height=35 * (len(table) + 1) + 3,
        )
    st.caption(
        "Every method at strength 1. Low marks the scores where a small value is good; for the "
        "others 1 is best (PSNR: higher). Interpolated MS can score well on QNR by changing "
        "nothing, so QNR only means something next to the detail."
    )


def _downloads(
    pair: TilePair,
    scene: Scene,
    fused: np.ndarray,
    plain: np.ndarray,
    display: str,
    reduced: bool,
) -> None:
    st.subheader("Save output")
    st.caption(
        "Reflectance cannot be negative: overshoot below zero beside bright edges is set to 0 in "
        "every result, as in the pipeline."
    )
    cols = st.columns(2)
    cols[0].download_button(
        "Image as shown (PNG)",
        encode_image(to_uint8(_picture(fused, scene.ms, scene.bands, display)), ".png"),
        file_name="pansharpened.png",
        mime="image/png",
    )
    if reduced:
        cols[1].caption("The reflectances can be saved at full resolution.")
        return
    cols[1].download_button(
        "Reflectances of every band (GeoTIFF, float32)",
        geotiff_bytes(Raster(fused, scene.bands, transform=pair.pan.transform, crs=pair.pan.crs)),
        file_name="pansharpened.tif",
        mime="image/tiff",
    )
