"""Reusable Streamlit building blocks: data sources, cached loading and image display."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ipstudio.core.paths import CONFIG_DIR, PROCESSED_DIR
from ipstudio.core.types import Raster
from ipstudio.io.image_io import SUPPORTED_EXTENSIONS, decode_image
from ipstudio.io.metadata import reflectance
from ipstudio.io.raster_io import RASTER_EXTENSIONS, read_raster_bytes
from ipstudio.io.sensors import load_sensors
from ipstudio.io.tiling import TilePair, load_tile_pair
from ipstudio.visualization.display import composite, percentile_stretch

__all__ = [
    "ImageSource",
    "band_statistics",
    "image_grid",
    "list_tile_pairs",
    "select_image_source",
    "show_tile_pair",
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


@st.cache_data(show_spinner="Decoding image...")
def _decode_upload(content: bytes, name: str) -> Raster:
    if Path(name).suffix.lower() in RASTER_EXTENSIONS:
        return read_raster_bytes(content, name)
    array = decode_image(content, source=name)
    names = ("gray",) if array.ndim == 2 else ("red", "green", "blue")
    return Raster(
        array.astype(np.float64), names, source_dtype=str(array.dtype), attrs={"source": name}
    )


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
            return ImageSource(label=key, tile_pair=_load_tile_pair(str(folder), name))
        extensions = sorted({e.lstrip(".") for e in (*SUPPORTED_EXTENSIONS, *RASTER_EXTENSIONS)})
        upload = st.file_uploader("Image or raster file", type=extensions)
        if not tiles:
            st.caption("No tile pairs found. Create some with `scripts/make_tiles.py`.")
        if upload is None:
            return None
        return ImageSource(label=upload.name, image=_decode_upload(upload.getvalue(), upload.name))


def image_grid(items: list[tuple[str, np.ndarray]], columns: int = 3) -> None:
    """Show ``(caption, image in [0, 1])`` pairs in a grid of equal-width columns."""
    for start in range(0, len(items), columns):
        cols = st.columns(columns)
        for col, (caption, image) in zip(cols, items[start : start + columns], strict=False):
            col.image(np.clip(image, 0.0, 1.0), caption=caption, width="stretch")


def band_statistics(raster: Raster) -> pd.DataFrame:
    """Per-band statistics of valid pixels; adds mean reflectance when coefficients are known."""
    data = raster.data if raster.data.ndim == 3 else raster.data[:, :, None]
    valid_mask = np.ones(data.shape[:2], dtype=bool)
    if raster.nodata is not None:
        valid_mask = ~np.all(data == raster.nodata, axis=2)
    refl = reflectance(raster) if raster.attrs.get("radiometry") else None
    if refl is not None and refl.ndim == 2:
        refl = refl[:, :, None]
    rows = []
    for index, name in enumerate(raster.band_names):
        valid = data[:, :, index][valid_mask]
        row = {
            "band": name,
            "min": valid.min(),
            "p2": np.percentile(valid, 2),
            "mean": valid.mean(),
            "p98": np.percentile(valid, 98),
            "max": valid.max(),
            "std": valid.std(),
        }
        if refl is not None:
            row["mean reflectance"] = refl[:, :, index][valid_mask].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("band")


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
