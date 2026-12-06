"""Reusable Streamlit building blocks: data sources, cached loading and image display."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ipstudio.core.paths import PROCESSED_DIR
from ipstudio.core.types import Raster
from ipstudio.io.image_io import SUPPORTED_EXTENSIONS, decode_image
from ipstudio.io.tiling import TilePair, load_tile_pair

__all__ = [
    "ImageSource",
    "band_statistics",
    "image_grid",
    "list_tile_pairs",
    "select_image_source",
]


@dataclass(frozen=True)
class ImageSource:
    """What the user selected: an ordinary image or a satellite PAN/MS tile pair."""

    label: str
    image: Raster | None = None
    tile_pair: TilePair | None = None


def list_tile_pairs(root: Path = PROCESSED_DIR) -> dict[str, tuple[Path, str]]:
    """Map ``"<sensor>/<tile>"`` to ``(folder, tile name)`` for every saved tile pair."""
    return {
        f"{meta.parent.name}/{meta.stem}": (meta.parent, meta.stem)
        for meta in sorted(root.glob("*/*.json"))
    }


@st.cache_data(show_spinner="Loading tile pair...")
def _load_tile_pair(folder: str, name: str) -> TilePair:
    return load_tile_pair(folder, name)


@st.cache_data(show_spinner="Decoding image...")
def _decode_upload(content: bytes, name: str) -> Raster:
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
        upload = st.file_uploader("Image file", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS])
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


def band_statistics(raster: Raster, scale: float | None = None) -> pd.DataFrame:
    """Per-band statistics table; ``scale`` adds a column converted to physical units."""
    data = raster.data if raster.data.ndim == 3 else raster.data[:, :, None]
    rows = []
    for index, name in enumerate(raster.band_names):
        band = data[:, :, index]
        valid = band[band != raster.nodata] if raster.nodata is not None else band.ravel()
        row = {
            "band": name,
            "min": valid.min(),
            "p2": np.percentile(valid, 2),
            "mean": valid.mean(),
            "p98": np.percentile(valid, 98),
            "max": valid.max(),
            "std": valid.std(),
        }
        if scale:
            row["mean reflectance"] = valid.mean() / scale
        rows.append(row)
    return pd.DataFrame(rows).set_index("band")
