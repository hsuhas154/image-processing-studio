"""Streamlit entry point.

Run from the repository root::

    streamlit run src/ipstudio/app/main.py
"""

from __future__ import annotations

import streamlit as st

from ipstudio.app.views import data_explorer, home, scene_browser


def main() -> None:
    """Configure the page and dispatch to the selected view."""
    st.set_page_config(page_title="Image Processing Studio", layout="wide")
    pages = {
        "Overview": [
            st.Page(home.render, title="Home", url_path="home", default=True),
        ],
        "Data": [
            st.Page(scene_browser.render, title="Scene Browser", url_path="scenes"),
            st.Page(data_explorer.render, title="Data Explorer", url_path="data"),
        ],
    }
    st.navigation(pages).run()


main()
