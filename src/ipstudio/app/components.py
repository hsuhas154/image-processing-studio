"""Reusable Streamlit building blocks: data sources, cached loading and image display."""

from __future__ import annotations

import base64
import functools
import html
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from ipstudio.core.blocks import block_grid
from ipstudio.core.paths import CONFIG_DIR, PROCESSED_DIR, RAW_DIR
from ipstudio.core.provenance import provenance
from ipstudio.core.statistics import HistogramAccumulator, MomentsAccumulator
from ipstudio.core.types import Raster
from ipstudio.io.image_io import SUPPORTED_EXTENSIONS, decode_image, encode_image
from ipstudio.io.overview import discover_products, scene_overview
from ipstudio.io.raster_io import RASTER_EXTENSIONS, read_raster_bytes
from ipstudio.io.sensors import SensorSpec, load_sensors
from ipstudio.io.tiling import TilePair, load_tile_pair
from ipstudio.visualization.display import (
    composite,
    fit_for_display,
    linear_stretch,
    outline_box,
    percentile_limits,
    percentile_stretch,
    to_uint8,
)

__all__ = [
    "ImageSource",
    "band_statistics",
    "change_scale_text",
    "crop_change",
    "detail_view",
    "image_grid",
    "list_tile_pairs",
    "outline_window",
    "pixel_exact_row",
    "raw_products",
    "record_setting",
    "scene_preview",
    "select_image_source",
    "sensors",
    "settings_download",
    "settings_sidebar",
    "settings_yaml",
    "show_tile_pair",
    "with_settings_export",
]


@dataclass(frozen=True)
class ImageSource:
    """What the user selected: an ordinary image or a satellite PAN/MS tile pair."""

    label: str
    image: Raster | None = None
    tile_pair: TilePair | None = None


def list_tile_pairs(root: Path = PROCESSED_DIR) -> dict[str, tuple[Path, str]]:
    """Map ``"<sensor>/<tile>"`` to ``(folder, tile name)`` for every complete saved tile pair.

    Only JSON files with both ``<name>_pan.tif`` and ``<name>_ms.tif`` next to them count, so
    run records of other tools in ``data/processed`` are ignored.
    """
    return {
        f"{meta.parent.name}/{meta.stem}": (meta.parent, meta.stem)
        for meta in sorted(root.glob("*/*.json"))
        if (meta.parent / f"{meta.stem}_pan.tif").is_file()
        and (meta.parent / f"{meta.stem}_ms.tif").is_file()
    }


@st.cache_data(show_spinner="Loading tile pair...")
def _load_tile_pair(folder: str, name: str) -> TilePair:
    return load_tile_pair(folder, name)


@st.cache_resource(max_entries=2, show_spinner="Decoding image...")
def _decode_upload(content: bytes, name: str) -> Raster:
    # cache_resource returns the same object (no per-rerun copy); nothing mutates it.
    # Ordinary images keep their native dtype (8-bit stays 1 byte per value); algorithms
    # convert block by block.
    if Path(name).suffix.lower() in RASTER_EXTENSIONS:
        return read_raster_bytes(content, name)
    array = decode_image(content, source=name)
    names = ("gray",) if array.ndim == 2 else ("red", "green", "blue")
    return Raster(array, names, source_dtype=str(array.dtype), attrs={"source": name})


def select_image_source() -> ImageSource | None:
    """Sidebar control to pick a saved satellite tile pair or upload an image."""
    tiles = list_tile_pairs()
    options = ["Satellite tile pair", "Upload an image"] if tiles else ["Upload an image"]
    with st.sidebar:
        st.subheader("Input")
        kind = st.radio("Source", options, label_visibility="collapsed")
        if kind == "Satellite tile pair":
            key = st.selectbox("Tile pair", list(tiles))
            folder, name = tiles[key]
            st.session_state[_SOURCE] = key
            return ImageSource(label=key, tile_pair=_load_tile_pair(str(folder), name))
        extensions = sorted({e.lstrip(".") for e in (*SUPPORTED_EXTENSIONS, *RASTER_EXTENSIONS)})
        upload = st.file_uploader("Image or raster file", type=extensions)
        if not tiles:
            st.caption("No tile pairs found. Create some with `scripts/make_tiles.py`.")
        if upload is None:
            return None
        st.session_state[_SOURCE] = upload.name
        return ImageSource(label=upload.name, image=_decode_upload(upload.getvalue(), upload.name))


def image_grid(items: list[tuple[str, np.ndarray]], columns: int = 3) -> None:
    """Show ``(caption, image in [0, 1])`` pairs in a grid of equal-width columns."""
    for start in range(0, len(items), columns):
        cols = st.columns(columns)
        for col, (caption, image) in zip(cols, items[start : start + columns], strict=False):
            col.image(np.clip(image, 0.0, 1.0), caption=caption, width="stretch")


def band_statistics(raster: Raster) -> pd.DataFrame:
    """Per-band statistics of valid pixels, streamed block by block in bounded memory.

    Exact for integer data (one histogram bin per value); for floating-point data the
    percentiles come from a 4096-bin histogram over the data range. Mean reflectance is added
    when radiometric coefficients are known.
    """
    data = raster.data
    bands = raster.n_bands
    integer = np.issubdtype(data.dtype, np.integer)
    if integer:
        low, high, bins = float(min(0, data.min())), float(data.max()) + 1.0, None
        bins = int(high - low)
    else:
        low, high, bins = float(data.min()), float(data.max()) + 1e-9, 4096
    hist = HistogramAccumulator(bands, (low, high), bins, nodata=raster.nodata)
    moments = MomentsAccumulator(bands, nodata=raster.nodata)
    for block in block_grid(raster.height, raster.width, 1024):
        r, c, h, w = block.core_window
        piece = data[r : r + h, c : c + w]
        hist.update(piece)
        moments.update(piece)
    p2, p98 = hist.percentiles([2, 98]).T
    table = pd.DataFrame(
        {
            "min": moments.minimum,
            "p2": p2,
            "mean": moments.mean,
            "p98": p98,
            "max": moments.maximum,
            "std": moments.std,
        },
        index=pd.Index(raster.band_names, name="band"),
    )
    coefficients = raster.attrs.get("radiometry")
    if coefficients and all(b in coefficients for b in raster.band_names):
        gains = np.array([coefficients[b][0] for b in raster.band_names])
        offsets = np.array([coefficients[b][1] for b in raster.band_names])
        table["mean reflectance"] = moments.mean * gains + offsets
    return table


def _composite_from(
    pair: TilePair, bands: Sequence[str], low: float, high: float
) -> np.ndarray | None:
    """Composite from the MS bands, or from the high-resolution bands if it needs them."""
    for raster in (pair.ms, pair.hr_bands):
        if raster is not None and set(bands) <= set(raster.band_names):
            return composite(raster, bands, low=low, high=high)
    return None


def show_tile_pair(pair: TilePair, low: float = 2.0, high: float = 98.0) -> None:
    """Show PAN, true and false colour composites, band statistics and grid alignment."""
    sensor = load_sensors(CONFIG_DIR / "sensors.yaml").get(pair.sensor)
    pan, ms = pair.pan, pair.ms
    pan_label = "Synthetic PAN" if pair.has_synthetic_pan else "PAN"
    st.markdown(
        f"**Sensor:** `{pair.sensor}` &nbsp; **{pan_label}:** {pan.width} x {pan.height} &nbsp; "
        f"**MS:** {ms.width} x {ms.height} x {ms.n_bands} &nbsp; **Ratio:** {pair.ratio}"
    )
    items = [(pan_label, percentile_stretch(pan.data, low, high, nodata=pan.nodata))]
    if sensor is not None:
        for label, bands in (
            ("True colour", sensor.true_color),
            ("False colour", sensor.false_color),
        ):
            image = _composite_from(pair, bands, low, high)
            if image is not None:
                items.append((f"{label} {tuple(bands)}", image))
    image_grid(items, columns=3)

    st.subheader("Band statistics (digital numbers)")
    st.dataframe(band_statistics(ms), width="stretch")
    if pair.hr_bands is not None:
        st.dataframe(band_statistics(pair.hr_bands), width="stretch")
    st.dataframe(band_statistics(pan), width="stretch")
    dx, dy = pair.ms_center_offset_pan_px
    st.caption(
        f"MS pixel centres sit at ({dx:+.2f}, {dy:+.2f}) PAN pixels from an edge-aligned grid. "
        "Pan-sharpening compensates for this offset when interpolating MS onto the PAN grid."
    )


DETAIL_SIZES = (256, 384, 512)


def pixel_exact_row(panels: Sequence[tuple[str, np.ndarray]]) -> str:
    """HTML for captioned images shown pixel for pixel, side by side.

    ``st.image`` shrinks an image to its column, which would silently turn a 1:1 view into a
    reduced one. Here every image keeps its own width in CSS pixels (one image pixel per CSS
    pixel); panels that do not fit beside each other wrap onto the next line instead.

    Parameters
    ----------
    panels : sequence of (str, np.ndarray)
        Caption and [0, 1] image (2-D or RGB) of each panel.
    """
    figures = []
    for caption, image01 in panels:
        height, width = image01.shape[:2]
        data = base64.b64encode(encode_image(to_uint8(image01), ".png")).decode("ascii")
        figures.append(
            f'<figure style="margin:0; flex:none; width:{width}px">'
            f'<img src="data:image/png;base64,{data}" alt="{html.escape(caption)}" '
            f'style="display:block; width:{width}px; height:{height}px; max-width:none">'
            '<figcaption style="text-align:center; font-size:0.875rem; opacity:0.6; '
            f'margin-top:0.35rem">{html.escape(caption)}</figcaption></figure>'
        )
    return f'<div style="display:flex; flex-wrap:wrap; gap:1rem">{"".join(figures)}</div>'


def change_scale_text(scale: float) -> str:
    """Caption text for the change panel's full scale: plain numbers, ``"no change"`` at 0."""
    if scale == 0:
        return "no change"
    value = f"{scale:,.0f}" if scale >= 100 else f"{scale:.3g}"
    return f"black and white = ±{value}"


def crop_change(
    result: np.ndarray,
    crop: np.ndarray,
    baseline: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Signed change ``result - baseline(crop)`` for display, and its full-scale value.

    Mid-grey is no change; black and white are minus and plus the 99th percentile of the
    change's magnitude (returned as ``scale``, 0 when nothing changed).
    """
    reference = baseline(crop) if baseline is not None else crop
    change = np.asarray(result, dtype=np.float64) - reference
    scale = float(np.percentile(np.abs(change), 99))
    return np.clip(0.5 + 0.5 * change / (scale or 1.0), 0.0, 1.0), scale


def detail_view(
    original: np.ndarray,
    read_result: Callable[[tuple[int, int, int, int]], np.ndarray],
    *,
    key: str,
    original_label: str = "Original",
    result_display: Callable[[np.ndarray], np.ndarray] | None = None,
    result_label: str = "original's display range",
    change_baseline: Callable[[np.ndarray], np.ndarray] | None = None,
    change_label: str = "mid-grey = 0",
    locator_side: int = 480,
) -> None:
    """Compare original and result at full resolution (1:1) in a movable window.

    Shrunk previews hide every detail finer than a few screen pixels, which is exactly what
    sharpening and restoration change. This view shows a crop at its native resolution: the
    original, the result, the change between them and a locator showing where the crop sits
    in the whole image.

    Parameters
    ----------
    original : np.ndarray
        Full-resolution input (any dtype; only the crop is read).
    read_result : callable
        Returns the full-resolution output for a ``(row, col, height, width)`` window.
    key : str
        Unique widget-key prefix for this view.
    original_label : str
        What the input is, for its caption (a simulation restores a degraded image).
    result_display : callable, optional
        Maps the result crop to ``[0, 1]`` for display. By default the result is drawn on the
        original crop's range, the honest comparison (brightness changes stay visible); a
        function such as its own stretch or an equalization keeps detail readable when the
        result is much darker or brighter than the original.
    result_label : str
        How the result is displayed, for its caption.
    change_baseline : callable, optional
        Maps the original crop into the result's units before the two are subtracted. By
        default they share units (filters, restoration); a display product in ``[0, 1]`` is
        compared with the original as displayed (its percentile stretch).
    change_label : str
        What the change is measured against, for its caption.
    locator_side : int
        Longest side of the locator preview.
    """
    height, width = original.shape[:2]
    cols = st.columns([1, 2, 2])
    size = cols[0].selectbox("Crop (pixels)", DETAIL_SIZES, index=1, key=f"{key}_size")
    size = min(size, height, width)
    half = size // 2
    centre_col = (
        cols[1].slider("Centre column", half, width - (size - half), width // 2, key=f"{key}_col")
        if width > size
        else half
    )
    centre_row = (
        cols[2].slider("Centre row", half, height - (size - half), height // 2, key=f"{key}_row")
        if height > size
        else half
    )
    window = (centre_row - half, centre_col - half, size, size)
    row, col = window[:2]

    crop = np.asarray(original[row : row + size, col : col + size], dtype=np.float64)
    result = np.asarray(read_result(window), dtype=np.float64)
    lo, hi = percentile_limits(crop)  # local contrast of the crop
    shown_result = (
        result_display(result) if result_display is not None else linear_stretch(result, lo, hi)
    )
    change, scale = crop_change(result, crop, change_baseline)

    locator = fit_for_display(original, locator_side)
    factor = max(1, int(np.ceil(max(height, width) / locator_side)))
    locator01 = percentile_stretch(locator, per_band=False)
    boxed = outline_box(
        locator01, row // factor, col // factor, (row + size) // factor, (col + size) // factor
    )
    st.html(
        pixel_exact_row(
            [
                (f"{original_label}, 1:1", linear_stretch(crop, lo, hi)),
                (f"Result, 1:1 ({result_label})", shown_result),
                (
                    f"Change, 1:1 ({change_label}; {change_scale_text(scale)})",
                    change,
                ),
                ("Where the crop is", boxed),
            ]
        )
    )


def sensors() -> dict[str, SensorSpec]:
    """Every sensor described in ``configs/sensors.yaml``."""
    return load_sensors(CONFIG_DIR / "sensors.yaml")


@st.cache_data(show_spinner="Scanning data/raw for products...")
def raw_products() -> dict[str, str]:
    """Product folders under ``data/raw``, each with the key of its sensor."""
    return discover_products(RAW_DIR, sensors())


@st.cache_data(show_spinner="Reading scene preview...")
def scene_preview(folder: str, sensor_key: str, bands: tuple[str, ...]) -> Raster:
    """Read a whole delivered scene at reduced resolution, at most 1600 pixels on a side."""
    return scene_overview(RAW_DIR / folder, sensors()[sensor_key], list(bands), max_size=1600)


def outline_window(
    image: np.ndarray, preview: Raster, ms_transform, window: tuple[int, int, int, int]
) -> np.ndarray:
    """Outline an MS-pixel window on a preview, mapping through both affine transforms."""
    row, col, h, w = window
    corners = [ms_transform * (c, r) for r, c in ((row, col), (row + h, col + w))]
    (c0, r0), (c1, r1) = (~preview.transform * xy for xy in corners)
    return outline_box(image, round(r0), round(c0), round(r1), round(c1))


_SETTINGS = "_page_settings"
_SOURCE = "_page_source"
#: Sidebar controls whose values are settings.
_CONTROLS = frozenset(
    {
        "checkbox",
        "multiselect",
        "number_input",
        "radio",
        "select_slider",
        "selectbox",
        "slider",
        "toggle",
    }
)


class SettingsSidebar:
    """``st.sidebar`` that remembers what every control returned, under the control's label.

    Pages use it in place of ``st.sidebar``; :func:`with_settings_export` then offers the
    remembered values as YAML. Everything else is passed on to ``st.sidebar`` unchanged.
    """

    def __getattr__(self, name: str):
        attribute = getattr(st.sidebar, name)
        if name not in _CONTROLS:
            return attribute

        def control(label: str, *args, **kwargs):
            value = attribute(label, *args, **kwargs)
            record_setting(label, value)
            return value

        return control


def settings_sidebar() -> SettingsSidebar:
    """Return the sidebar, with its controls' values recorded for the settings file."""
    return SettingsSidebar()


def record_setting(label: str, value) -> None:
    """Add a setting chosen outside the sidebar to the page's settings file."""
    st.session_state.setdefault(_SETTINGS, {})[label] = value


def with_settings_export(page: str) -> Callable[[Callable[[], None]], Callable[[], None]]:
    """Wrap a page's ``render`` so that the sidebar offers the page's settings as YAML."""

    def wrap(render: Callable[[], None]) -> Callable[[], None]:
        @functools.wraps(render)
        def run() -> None:
            st.session_state[_SETTINGS] = {}
            st.session_state[_SOURCE] = None
            render()
            values = st.session_state.get(_SETTINGS) or {}
            if values:
                settings_download(page, values, source=st.session_state.get(_SOURCE))

        return run

    return wrap


def settings_yaml(page: str, settings: dict, *, source: str | None = None) -> str:
    """Write the settings file's text: page, image, settings and the code's version."""
    record = {"page": page}
    if source is not None:
        record["image"] = source
    record["settings"] = {k: _plain(v) for k, v in settings.items()}
    record |= {k: v for k, v in provenance().items() if k != "created_utc"}
    return yaml.safe_dump(record, sort_keys=False, allow_unicode=True)


def settings_download(page: str, settings: dict, *, source: str | None = None) -> None:
    """Offer settings as YAML in the sidebar, to note or repeat a result.

    Parameters
    ----------
    page : str
        The page's title; also names the file.
    settings : dict
        Setting name to value, as the page's controls show them.
    source : str, optional
        The image the settings were applied to.
    """
    text = settings_yaml(page, settings, source=source)
    stem = page.lower().replace(" ", "_").replace("-", "_")
    st.sidebar.divider()
    st.sidebar.download_button(
        "Settings (YAML)",
        text,
        file_name=f"{stem}_settings.yaml",
        mime="application/x-yaml",
        help="The page's current settings, the image they apply to and the code version.",
    )


def _plain(value):
    """YAML-friendly builtins for a setting's value."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
