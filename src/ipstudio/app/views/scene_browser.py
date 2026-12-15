"""Scene browser: preview a whole delivered scene and pick a full-resolution region from it."""

from __future__ import annotations

import streamlit as st

from ipstudio.app.components import (
    image_grid,
    outline_window,
    raw_products,
    scene_preview,
    sensors,
    settings_sidebar,
    show_tile_pair,
    with_settings_export,
)
from ipstudio.core.paths import PROCESSED_DIR, RAW_DIR
from ipstudio.io.raster_io import describe_raster
from ipstudio.io.sensors import find_band_file
from ipstudio.io.tiling import TilePair, read_tile_pair, save_tile_pair
from ipstudio.visualization.display import percentile_stretch

REGION_SIZES = (128, 256, 512, 1024)


@st.cache_data(show_spinner="Reading full-resolution region...")
def _region(folder: str, sensor_key: str, window: tuple[int, int, int, int]) -> TilePair:
    return read_tile_pair(RAW_DIR / folder, sensor_key, sensors()[sensor_key], window)


@with_settings_export("Scene Browser")
def render() -> None:
    """Draw the scene browser page."""
    st.title("Scene Browser")
    products = raw_products()
    if not products:
        st.info("No products found under data/raw. See data/README.md for supported sensors.")
        return

    sb = settings_sidebar()
    sb.subheader("Scene")
    folder = sb.selectbox("Product", list(products))
    sensor_key = products[folder]
    composite = sb.radio("Preview", ["True colour", "False colour"], horizontal=True)
    size = sb.selectbox("Region size (MS pixels)", REGION_SIZES, index=1)

    sensor = sensors()[sensor_key]
    ms_info = describe_raster(find_band_file(RAW_DIR / folder, sensor.ms[0]))
    st.markdown(
        f"**Sensor:** `{sensor_key}` ({sensor.description}) &nbsp; **MS scene:** "
        f"{ms_info.width} x {ms_info.height} pixels &nbsp; **PAN scene:** "
        f"{ms_info.width * sensor.ratio} x {ms_info.height * sensor.ratio} pixels (approx.)"
    )

    half = size // 2
    cols = st.columns(2)
    row = cols[0].slider("Region centre row (MS)", half, ms_info.height - half, ms_info.height // 2)
    col = cols[1].slider(
        "Region centre column (MS)", half, ms_info.width - half, ms_info.width // 2
    )
    window = (row - half, col - half, size, size)
    st.session_state["_page_settings"] |= {
        "Region centre row (MS)": row,
        "Region centre column (MS)": col,
    }

    bands = sensor.true_color if composite == "True colour" else sensor.false_color
    preview = scene_preview(folder, sensor_key, tuple(bands))
    shown = percentile_stretch(preview.data, nodata=preview.nodata)
    image_grid(
        [
            (
                f"Whole scene ({composite.lower()}, reduced resolution)",
                outline_window(shown, preview, ms_info.transform, window),
            )
        ],
        columns=1,
    )

    if st.button("Load region at full resolution", type="primary"):
        st.session_state["scene_region"] = (folder, sensor_key, window)
    selection = st.session_state.get("scene_region")
    if selection is None or selection[0] != folder:
        return

    pair = _region(*selection)
    st.subheader("Selected region")
    show_tile_pair(pair)
    if st.button("Save region as tile pair"):
        name = f"{sensor_key}_r{selection[2][0]}_c{selection[2][1]}_s{selection[2][2]}"
        save_tile_pair(pair, PROCESSED_DIR / sensor_key, name)
        st.success(f"Saved {name} to data/processed/{sensor_key}/.")
