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


def test_tile_listing_ignores_unrelated_json(tmp_path):
    from ipstudio.app.components import list_tile_pairs

    (tmp_path / "spot6_7").mkdir()
    (tmp_path / "filtered").mkdir()
    for suffix in ("_pan.tif", "_ms.tif", ".json"):
        (tmp_path / "spot6_7" / f"tile{suffix}").write_bytes(b"")
    (tmp_path / "filtered" / "run_record.json").write_text("{}", encoding="utf-8")
    assert list(list_tile_pairs(tmp_path)) == ["spot6_7/tile"]


def test_frequency_page_renders_every_operation():
    def page():
        from ipstudio.app.views import frequency_domain

        frequency_domain.render()

    app = AppTest.from_function(page, default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value == "Frequency Domain"
    type_boxes = [s for s in app.sidebar.selectbox if s.label == "Type"]
    if not type_boxes:  # no tile pairs and no upload on this machine: input prompt only
        return
    for option in type_boxes[0].options:
        next(s for s in app.sidebar.selectbox if s.label == "Type").select(option).run()
        assert not app.exception, option
