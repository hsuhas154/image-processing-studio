"""Public copies of pipeline reports."""

import json

import numpy as np
import pytest
from PIL import Image

from ipstudio.pipeline.publish import publish_report, write_index


def _run(folder, sensor="made_up", damaged=True):
    for name in ("figures", "products"):
        (folder / name).mkdir(parents=True)
    pixels = np.random.default_rng(0).integers(0, 255, (40, 60, 4), dtype=np.uint8)
    Image.fromarray(pixels).save(folder / "figures" / "overview.png")
    (folder / "products" / "sharpened.tif").write_bytes(b"large")
    (folder / "report.md").write_text("# Report\n\n![Overview](figures/overview.png)\n")
    (folder / "config.yaml").write_text("region:\n  size: 512\n")
    (folder / "scores.csv").write_text(
        "scale,score,interpolated,sharpened\nreduced,ERGAS,5.915,2.99\nfull,QNR,0.9,0.95\n"
    )
    record = {"sensor": sensor, "product": f"{sensor}_2024", "ms_window": [10, 20, 512, 512]}
    if damaged:
        record["damage_test"] = {
            "scores_against_the_clean_result": {
                "not corrected": {"ERGAS": 1.049},
                "corrected": {"ERGAS": 0.131},
            }
        }
    (folder / "run.json").write_text(json.dumps(record))
    return folder


def test_the_copy_has_the_report_and_no_products(tmp_path):
    report = publish_report(_run(tmp_path / "run"), tmp_path / "reports")
    folder = tmp_path / "reports" / "made_up"
    assert report == folder / "report.md"
    assert {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} == {
        "report.md",
        "run.json",
        "scores.csv",
        "config.yaml",
        "figures/overview.jpg",
    }
    assert "(figures/overview.jpg)" in report.read_text()
    with Image.open(folder / "figures" / "overview.jpg") as image:
        assert image.size == (60, 40)


def test_a_newer_run_replaces_the_report_and_nothing_else(tmp_path):
    reports = tmp_path / "reports"
    publish_report(_run(tmp_path / "first"), reports)
    (reports / "made_up" / "old.txt").write_text("from the earlier report")
    publish_report(_run(tmp_path / "second"), reports)
    assert not (reports / "made_up" / "old.txt").exists()

    (reports / "other").mkdir()
    (reports / "other" / "notes.txt").write_text("not a report")
    with pytest.raises(FileExistsError):
        publish_report(_run(tmp_path / "third", sensor="other"), reports)
    assert (reports / "other" / "notes.txt").exists()


def test_a_folder_that_is_no_run_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"run\.json"):
        publish_report(tmp_path, tmp_path / "reports")


def test_the_index_takes_its_numbers_from_the_runs(tmp_path):
    reports = tmp_path / "reports"
    publish_report(_run(tmp_path / "a", sensor="a"), reports)
    publish_report(_run(tmp_path / "b", sensor="b", damaged=False), reports)
    text = write_index(reports).read_text()
    window = "512 x 512 from row 10, column 20"
    assert f"| [a_2024](a/report.md) | {window} | 5.92 | 2.99 | 1.05 | 0.13 |" in text
    assert f"| [b_2024](b/report.md) | {window} | 5.92 | 2.99 | - | - |" in text
    command = "python -m ipstudio.pipeline data/raw/{}_2024 --window 10 20"
    assert f"{command.format('a')} --damage-test\n{command.format('b')}\n" in text
