"""Scene browser: preview a whole delivered scene and pick a full-resolution region from it."""

from __future__ import annotations

import numpy as np
import streamlit as st

from ipstudio.app.components import image_grid, show_tile_pair
from ipstudio.core.paths import CONFIG_DIR, PROCESSED_DIR, RAW_DIR
from ipstudio.core.types import Raster
from ipstudio.io.overview import discover_products, scene_overview
from ipstudio.io.raster_io import describe_raster
from ipstudio.io.sensors import SensorSpec, find_band_file, load_sensors
from ipstudio.io.tiling import TilePair, read_tile_pair, save_tile_pair
from ipstudio.visualization.display import percentile_stretch

REGION_SIZES = (128, 256, 512, 1024)


def _sensors() -> dict[str, SensorSpec]:
    return load_sensors(CONFIG_DIR / "sensors.yaml")


@st.cache_data(show_spinner="Scanning data/raw for products...")
def _products() -> dict[str, str]:
    return discover_products(RAW_DIR, _sensors())


@st.cache_data(show_spinner="Reading scene preview...")
def _overview(folder: str, sensor_key: str, composite: str) -> Raster:
    sensor = _sensors()[sensor_key]
    bands = sensor.true_color if composite == "True colour" else sensor.false_color
    return scene_overview(RAW_DIR / folder, sensor, bands, max_size=1600)


@st.cache_data(show_spinner="Reading full-resolution region...")
def _region(folder: str, sensor_key: str, window: tuple[int, int, int, int]) -> TilePair:
    return read_tile_pair(RAW_DIR / folder, sensor_key, _sensors()[sensor_key], window)


def render() -> None:
    """Draw the scene browser page."""
    st.title("Scene Browser")
    products = _products()
    if not products:
        st.info("No products found under data/raw. See data/README.md for supported sensors.")
        return

    with st.sidebar:
        st.subheader("Scene")
        folder = st.selectbox("Product", list(products))
        sensor_key = products[folder]
        composite = st.radio("Preview", ["True colour", "False colour"], horizontal=True)
        size = st.selectbox("Region size (MS pixels)", REGION_SIZES, index=1)

    sensor = _sensors()[sensor_key]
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

    preview = _overview(folder, sensor_key, composite)
    shown = percentile_stretch(preview.data, nodata=preview.nodata)
    image_grid(
        [
            (
                f"Whole scene ({composite.lower()}, reduced resolution)",
                _draw_window(shown, preview, ms_info.transform, window),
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


def _draw_window(
    image: np.ndarray, preview: Raster, ms_transform, window: tuple[int, int, int, int]
) -> np.ndarray:
    """Outline an MS-pixel window on the preview, mapping through both affine transforms."""
    row, col, h, w = window
    corners = [ms_transform * (c, r) for r, c in ((row, col), (row + h, col + w))]
    (c0, r0), (c1, r1) = (~preview.transform * xy for xy in corners)
    height, width = image.shape[:2]
    r0, r1 = (int(np.clip(round(v), 0, height - 1)) for v in (min(r0, r1), max(r0, r1)))
    c0, c1 = (int(np.clip(round(v), 0, width - 1)) for v in (min(c0, c1), max(c0, c1)))
    out = image.copy() if image.ndim == 3 else np.repeat(image[:, :, None], 3, axis=2)
    colour = np.array([1.0, 0.9, 0.0])
    thickness = max(2, min(height, width) // 300)
    for r_slice, c_slice in (
        (slice(r0, r0 + thickness), slice(c0, c1 + 1)),
        (slice(max(r1 - thickness + 1, 0), r1 + 1), slice(c0, c1 + 1)),
        (slice(r0, r1 + 1), slice(c0, c0 + thickness)),
        (slice(r0, r1 + 1), slice(max(c1 - thickness + 1, 0), c1 + 1)),
    ):
        out[r_slice, c_slice] = colour
    return out
