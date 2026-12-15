"""Saved results: what each folder is, and how a report is shown."""

import json

from ipstudio.app.results import list_results, pipeline_summary, report_blocks, study_script


def _run(folder, damaged=True):
    folder.mkdir(parents=True)
    record = {"product": "scene_2024", "ms_window": [10, 20, 256, 256], "seconds": 12.3}
    if damaged:
        record["damage_test"] = {
            "scores_against_the_clean_result": {
                "not corrected": {"ERGAS": 1.9},
                "corrected": {"ERGAS": 0.2},
            }
        }
    (folder / "run.json").write_text(json.dumps(record))
    (folder / "report.md").write_text("# Report\n")
    (folder / "scores.csv").write_text(
        "scale,score,meaning,best,interpolated,sharpened\n"
        "reduced,ERGAS,error,low,5.5,2.2\nfull,QNR,kept,high,0.9,0.8\n"
    )
    return folder


def test_folders_are_listed_newest_first_and_other_files_ignored(tmp_path):
    _run(tmp_path / "20261214_203357_pipeline_pleiades_neo")
    (tmp_path / "20261215_101500_fusion").mkdir()
    (tmp_path / "block_benchmark.jsonl").write_text("{}")
    (tmp_path / "notes").mkdir()
    found = list_results(tmp_path)
    assert [r.kind for r in found] == ["fusion", "pipeline_pleiades_neo"]
    assert [r.is_pipeline_run for r in found] == [False, True]
    assert found[1].label == "2026-12-14 20:33:57  pipeline_pleiades_neo"
    assert list_results(tmp_path / "missing") == []


def test_a_run_is_summed_up_by_its_headline_scores(tmp_path):
    summary = pipeline_summary(_run(tmp_path / "run"))
    assert summary == {
        "product": "scene_2024",
        "region": "256 x 256 from (10, 20)",
        "seconds": 12.3,
        "ERGAS interpolated": 5.5,
        "ERGAS sharpened": 2.2,
        "damaged, not corrected": 1.9,
        "damaged, corrected": 0.2,
    }
    plain = pipeline_summary(_run(tmp_path / "plain", damaged=False))
    assert plain["damaged, corrected"] is None


def test_report_images_are_taken_out_and_headings_moved_down():
    text = "# Title\n\nIntro.\n\n![Overview](figures/overview.png)\n\n## Scores\n\n| a |\n"
    assert report_blocks(text) == [
        ("text", "## Title\n\nIntro."),
        ("image", "figures/overview.png"),
        ("text", "### Scores\n\n| a |"),
    ]


def test_every_study_is_traced_to_its_script():
    command, description = study_script("registration_cross-sensor")
    assert command == "scripts/registration_study.py"
    assert description.startswith("Co-registration study")
    assert study_script("restoration_study")[0] == "scripts/restoration_study.py"
    assert study_script("pipeline_spot6_7") is None
