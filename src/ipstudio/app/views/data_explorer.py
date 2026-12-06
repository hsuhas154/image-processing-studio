"""Data explorer: load a tile pair or an image and inspect bands, composites and statistics."""

from __future__ import annotations

import streamlit as st

from ipstudio.app.components import band_statistics, image_grid, select_image_source
from ipstudio.core.paths import CONFIG_DIR
from ipstudio.core.types import Raster
from ipstudio.io.sensors import load_sensors
from ipstudio.io.tiling import TilePair
from ipstudio.visualization.display import composite, percentile_stretch


def render() -> None:
    """Draw the data explorer page."""
    st.title("Data Explorer")
    source = select_image_source()
    if source is None:
        st.info("Choose a satellite tile pair or upload an image in the sidebar.")
        return

    with st.sidebar:
        st.subheader("Display stretch")
        low, high = st.slider("Percentile range", 0.0, 100.0, (2.0, 98.0), step=0.5)

    if source.tile_pair is not None:
        _render_tile_pair(source.tile_pair, low, high)
    else:
        _render_image(source.image, source.label, low, high)


def _render_tile_pair(pair: TilePair, low: float, high: float) -> None:
    sensor = load_sensors(CONFIG_DIR / "sensors.yaml").get(pair.sensor)
    pan, ms = pair.pan, pair.ms
    st.markdown(
        f"**Sensor:** `{pair.sensor}` &nbsp; **PAN:** {pan.width} x {pan.height} &nbsp; "
        f"**MS:** {ms.width} x {ms.height} x {ms.n_bands} &nbsp; **Ratio:** {pair.ratio}"
    )
    items = [("PAN", percentile_stretch(pan.data, low, high, nodata=pan.nodata))]
    if sensor is not None:
        items.append(
            (
                f"MS true colour {sensor.true_color}",
                composite(ms, sensor.true_color, low=low, high=high),
            )
        )
        items.append(
            (
                f"MS false colour {sensor.false_color}",
                composite(ms, sensor.false_color, low=low, high=high),
            )
        )
    image_grid(items, columns=3)

    scale = sensor.reflectance_scale if sensor else None
    st.subheader("Band statistics (digital numbers)")
    st.dataframe(band_statistics(ms, scale), width="stretch")
    st.dataframe(band_statistics(pan, scale), width="stretch")
    dx, dy = pair.ms_center_offset_pan_px
    st.caption(
        f"MS pixel centres sit at ({dx:+.2f}, {dy:+.2f}) PAN pixels from an edge-aligned grid. "
        "Pan-sharpening compensates for this offset when interpolating MS onto the PAN grid."
    )


def _render_image(image: Raster, label: str, low: float, high: float) -> None:
    st.markdown(
        f"**File:** `{label}` &nbsp; **Size:** {image.width} x {image.height} &nbsp; "
        f"**Bands:** {image.n_bands} &nbsp; **Stored as:** `{image.source_dtype}`"
    )
    image_grid(
        [
            (
                "Original (stretched for display)",
                percentile_stretch(image.data, low, high, per_band=False),
            )
        ],
        columns=1,
    )
    st.subheader("Channel statistics")
    st.dataframe(band_statistics(image), width="stretch")
