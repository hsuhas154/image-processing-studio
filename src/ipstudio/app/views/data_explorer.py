"""Data explorer: load a tile pair or an image and inspect bands, composites and statistics."""

from __future__ import annotations

import streamlit as st

from ipstudio.app.components import (
    band_statistics,
    image_grid,
    select_image_source,
    settings_sidebar,
    show_tile_pair,
    with_settings_export,
)
from ipstudio.core.types import Raster
from ipstudio.visualization.display import composite, fit_for_display, percentile_stretch


@with_settings_export("Data Explorer")
def render() -> None:
    """Draw the data explorer page."""
    st.title("Data Explorer")
    source = select_image_source()
    if source is None:
        st.info("Choose a satellite tile pair or upload an image in the sidebar.")
        return

    st.sidebar.subheader("Display stretch")
    low, high = settings_sidebar().slider("Percentile range", 0.0, 100.0, (2.0, 98.0), step=0.5)

    if source.tile_pair is not None:
        show_tile_pair(source.tile_pair, low, high)
    else:
        _render_image(source.image, source.label, low, high)


def _render_image(image: Raster, label: str, low: float, high: float) -> None:
    st.markdown(
        f"**File:** `{label}` &nbsp; **Size:** {image.width} x {image.height} &nbsp; "
        f"**Bands:** {image.n_bands} &nbsp; **Stored as:** `{image.source_dtype}`"
        + (f" &nbsp; **CRS:** `{image.crs}`" if image.crs else "")
    )
    # Display works on a block-averaged preview; statistics below use every pixel.
    preview = Raster(fit_for_display(image.data), image.band_names, nodata=image.nodata)
    if image.n_bands in (1, 3) and image.band_names in (("gray",), ("red", "green", "blue")):
        shown = percentile_stretch(preview.data, low, high, per_band=False, nodata=image.nodata)
        image_grid([("Original (stretched for display)", shown)], columns=1)
    elif image.n_bands == 1:
        shown = percentile_stretch(preview.data, low, high, nodata=image.nodata)
        image_grid([(image.band_names[0], shown)], columns=1)
    else:
        names = list(image.band_names)
        cols = st.columns(3)
        picks = [
            col.selectbox(channel, names, index=min(i, len(names) - 1), key=f"rgb_{channel}")
            for i, (col, channel) in enumerate(zip(cols, ("Red", "Green", "Blue"), strict=True))
        ]
        image_grid(
            [(f"Composite {tuple(picks)}", composite(preview, picks, low=low, high=high))],
            columns=1,
        )
    st.subheader("Band statistics")
    st.dataframe(band_statistics(image), width="stretch")
