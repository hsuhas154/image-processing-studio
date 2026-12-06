"""Smoke tests: every page renders without raising, using Streamlit's headless test runner."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
MAIN = Path(__file__).resolve().parents[2] / "src" / "ipstudio" / "app" / "main.py"


def test_home_page_renders():
    app = AppTest.from_file(str(MAIN), default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Image Processing Studio"


def test_data_explorer_renders_without_input():
    def page():
        from ipstudio.app.views import data_explorer

        data_explorer.render()

    app = AppTest.from_function(page, default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Data Explorer"


def test_scene_browser_renders():
    def page():
        from ipstudio.app.views import scene_browser

        scene_browser.render()

    app = AppTest.from_function(page, default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value == "Scene Browser"
