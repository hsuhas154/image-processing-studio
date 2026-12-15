"""Pipeline and Experiments pages, and the settings every page can save."""

import json
import shutil

import pytest
import yaml

from ipstudio.core.config import from_dict, to_dict
from ipstudio.pipeline.config import PipelineConfig, load_pipeline_config

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _has_products():
    from ipstudio.app.components import raw_products

    return bool(raw_products())


def test_the_settings_file_gives_the_same_settings_back():
    config = load_pipeline_config()
    text = yaml.safe_dump(to_dict(config), sort_keys=False)
    assert from_dict(PipelineConfig, yaml.safe_load(text)) == config


def test_sidebar_controls_are_recorded_as_settings():
    def page():
        import streamlit as st

        from ipstudio.app.components import settings_sidebar, with_settings_export

        @with_settings_export("Made Up")
        def render():
            sb = settings_sidebar()
            sb.subheader("Controls")
            sb.slider("Strength", 0.0, 2.0, 1.25)
            sb.selectbox("Method", ["a", "b"], index=1)
            st.write("done")

        render()

    app = AppTest.from_function(page).run()
    assert not app.exception
    assert app.session_state["_page_settings"] == {"Strength": 1.25, "Method": "b"}


def test_the_settings_file_names_page_image_and_version():
    from ipstudio.app.components import settings_yaml

    record = yaml.safe_load(
        settings_yaml("Made Up", {"Range": (2.0, 98.0), "On": True}, source="tile")
    )
    assert record["page"] == "Made Up"
    assert record["image"] == "tile"
    assert record["settings"] == {"Range": [2.0, 98.0], "On": True}
    assert {"ipstudio_version", "git_revision"} <= set(record)


@pytest.mark.skipif(not _has_products(), reason="no products under data/raw")
def test_the_pipeline_page_runs_a_region_with_the_damage_test():
    app = AppTest.from_string(
        "from ipstudio.app.views import pipeline\npipeline.render()\n", default_timeout=600
    ).run()
    assert not app.exception
    assert app.code[0].value.startswith("python -m ipstudio.pipeline data/raw/")
    size = next(s for s in app.sidebar.selectbox if s.label == "Side (MS pixels)")
    size.set_value(256).run()
    app.sidebar.checkbox[0].check().run()
    app.button[0].click().run()
    assert not app.exception
    stages = app.table[0].value
    assert list(stages["Stage"].str[:2]) == [f"S{i}" for i in range(1, 9)]
    assert set(stages.loc[stages["Branch"] == "visual", "Stage"]) == {"S6 Present"}
    assert app.code[0].value.endswith("--size 256 --damage-test")
    assert not app.warning
    next(s for s in app.sidebar.selectbox if s.label == "Method").set_value("PCA").run()
    assert "settings have changed" in app.warning[0].value


def test_the_experiments_page_shows_runs_and_studies(tmp_path, monkeypatch):
    from ipstudio.app.views import experiments

    monkeypatch.setattr(experiments, "RESULTS", tmp_path)
    run = tmp_path / "20261214_203357_pipeline_made_up"
    (run / "figures").mkdir(parents=True)
    (run / "run.json").write_text(
        json.dumps(
            {
                "product": "made_up",
                "ms_window": [0, 0, 256, 256],
                "seconds": 9.0,
                "stages": [{"key": "S1", "title": "Inspect", "status": "done", "summary": "ok"}],
            }
        )
    )
    (run / "scores.csv").write_text(
        "scale,score,meaning,best,interpolated,sharpened\nreduced,ERGAS,error,low,5.5,2.2\n"
    )
    (run / "report.md").write_text("# Run\n\n![Overview](figures/overview.png)\n\nText.\n")
    older = tmp_path / "20261213_101010_pipeline_made_up"
    shutil.copytree(run, older)
    record = json.loads((older / "run.json").read_text())
    (older / "run.json").write_text(json.dumps({**record, "stages": []}))
    study = tmp_path / "20261215_101500_fusion"
    study.mkdir()
    (study / "levels.csv").write_text("levels,gain\n1,3.0\n4,18.0\n")
    script = "from ipstudio.app.views import experiments\nexperiments.render()\n"
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception
    runs = app.dataframe[0].value
    assert runs["product"].tolist() == ["made_up", "made_up"]
    assert runs["damaged, corrected"].tolist() == ["no test", "no test"]
    assert any("Missing figure" in c.value for c in app.caption)
    compare = next(s for s in app.sidebar.selectbox if s.label == "Compare with")
    compare.set_value(compare.options[1]).run()
    assert not app.exception
    findings = app.table[0].value
    assert findings["(1)"].tolist() == ["**done**: ok"] and findings["(2)"].tolist() == ["-"]
    app.sidebar.radio[0].set_value("Studies").run()
    assert not app.exception
    assert app.dataframe[0].value["gain"].tolist() == [3.0, 18.0]
    assert any("fusion_study.py" in c.value for c in app.caption)
