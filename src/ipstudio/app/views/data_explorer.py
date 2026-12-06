"""Data explorer: load a tile pair or an image and inspect bands, composites and statistics."""

from __future__ import annotations

from collections.abc import Sequence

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


def _composite_from(pair: TilePair, bands: Sequence[str], low: float, high: float):
    """Composite from the MS bands, or from the high-resolution bands if it needs them."""
    for raster in (pair.ms, pair.hr_bands):
        if raster is not None and set(bands) <= set(raster.band_names):
            return composite(raster, bands, low=low, high=high)
    return None


def _render_tile_pair(pair: TilePair, low: float, high: float) -> None:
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


def _render_image(image: Raster, label: str, low: float, high: float) -> None:
    st.markdown(
        f"**File:** `{label}` &nbsp; **Size:** {image.width} x {image.height} &nbsp; "
        f"**Bands:** {image.n_bands} &nbsp; **Stored as:** `{image.source_dtype}`"
        + (f" &nbsp; **CRS:** `{image.crs}`" if image.crs else "")
    )
    if image.n_bands in (1, 3) and image.band_names in (("gray",), ("red", "green", "blue")):
        shown = percentile_stretch(image.data, low, high, per_band=False, nodata=image.nodata)
        image_grid([("Original (stretched for display)", shown)], columns=1)
    elif image.n_bands == 1:
        shown = percentile_stretch(image.data, low, high, nodata=image.nodata)
        image_grid([(image.band_names[0], shown)], columns=1)
    else:
        names = list(image.band_names)
        cols = st.columns(3)
        picks = [
            col.selectbox(channel, names, index=min(i, len(names) - 1), key=f"rgb_{channel}")
            for i, (col, channel) in enumerate(zip(cols, ("Red", "Green", "Blue"), strict=True))
        ]
        image_grid(
            [(f"Composite {tuple(picks)}", composite(image, picks, low=low, high=high))], columns=1
        )
    st.subheader("Band statistics")
    st.dataframe(band_statistics(image), width="stretch")
