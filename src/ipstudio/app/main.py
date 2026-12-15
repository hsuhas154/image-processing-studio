"""Streamlit entry point.

Run from the repository root::

    streamlit run src/ipstudio/app/main.py
"""

from __future__ import annotations

import streamlit as st

from ipstudio.app.views import (
    data_explorer,
    experiments,
    features,
    frequency_domain,
    home,
    image_fusion,
    pan_sharpening,
    pipeline,
    restoration,
    scene_browser,
    spatial_domain,
)


def main() -> None:
    """Configure the page and dispatch to the selected view."""
    st.set_page_config(page_title="Image Processing Studio", layout="wide")
    pages = {
        "Overview": [
            st.Page(home.render, title="Home", url_path="home", default=True),
        ],
        "Pipeline": [
            st.Page(pipeline.render, title="Pipeline", url_path="pipeline"),
            st.Page(experiments.render, title="Experiments", url_path="experiments"),
        ],
        "Data": [
            st.Page(scene_browser.render, title="Scene Browser", url_path="scenes"),
            st.Page(data_explorer.render, title="Data Explorer", url_path="data"),
        ],
        "Processing": [
            st.Page(spatial_domain.render, title="Spatial Domain", url_path="spatial"),
            st.Page(frequency_domain.render, title="Frequency Domain", url_path="frequency"),
            st.Page(restoration.render, title="Restoration", url_path="restoration"),
            st.Page(image_fusion.render, title="Image Fusion", url_path="fusion"),
            st.Page(pan_sharpening.render, title="Pan-Sharpening", url_path="pansharpening"),
        ],
        "Analysis": [
            st.Page(features.render, title="Features", url_path="features"),
        ],
    }
    st.navigation(pages).run()


main()
