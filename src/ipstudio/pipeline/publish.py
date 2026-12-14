"""Public copies of pipeline reports, small enough for the repository.

A run folder holds tens of megabytes of GeoTIFFs and stays out of version control. Its report, its
figures, its scores and its settings say what was found and are small: :func:`publish_report`
copies those, with the figures as JPEG, and :func:`write_index` lists every published report.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from PIL import Image

from ipstudio.pipeline.config import RegionSettings

__all__ = ["publish_report", "write_index"]

_COPIED = ("run.json", "scores.csv", "config.yaml")
_QUALITY = 90
_MISSING = "-"


def publish_report(run_folder: Path, reports_folder: Path) -> Path:
    """Copy one run's report, without its products, to ``reports_folder/<sensor>``.

    An earlier report of the same sensor is replaced; a folder without a ``run.json`` is not a
    published report and is left alone.

    Parameters
    ----------
    run_folder : Path
        Folder written by :func:`ipstudio.pipeline.report.save_run`.
    reports_folder : Path
        Folder of all published reports.

    Returns
    -------
    Path
        The published ``report.md``.

    Raises
    ------
    FileNotFoundError
        If ``run_folder`` does not hold a complete run.
    FileExistsError
        If the destination exists but is not a published report.
    """
    needed = ("report.md", *_COPIED)
    missing = [name for name in needed if not (run_folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{run_folder} is not a pipeline run: no {', '.join(missing)}")

    sensor = json.loads((run_folder / "run.json").read_text(encoding="utf-8"))["sensor"]
    target = reports_folder / sensor
    if target.exists():
        if not (target / "run.json").is_file():
            raise FileExistsError(f"{target} exists and is not a published report")
        shutil.rmtree(target)
    (target / "figures").mkdir(parents=True)

    text = (run_folder / "report.md").read_text(encoding="utf-8")
    for figure in sorted((run_folder / "figures").glob("*.png")):
        name = f"{figure.stem}.jpg"
        with Image.open(figure) as image:
            image.convert("RGB").save(
                target / "figures" / name, quality=_QUALITY, subsampling=0, optimize=True
            )
        text = text.replace(f"figures/{figure.name}", f"figures/{name}")
    report = target / "report.md"
    report.write_text(text, encoding="utf-8")
    for name in _COPIED:
        shutil.copyfile(run_folder / name, target / name)
    return report


def _row(folder: Path) -> list[str]:
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    with (folder / "scores.csv").open(encoding="utf-8", newline="") as file:
        ergas = next(
            row
            for row in csv.DictReader(file)
            if (row["scale"], row["score"]) == ("reduced", "ERGAS")
        )
    row, col, height, width = record["ms_window"]
    damage = (record.get("damage_test") or {}).get("scores_against_the_clean_result", {})
    return [
        f"[{record['product']}]({folder.name}/report.md)",
        f"{height} x {width} from row {row}, column {col}",
        *(f"{float(ergas[key]):.2f}" for key in ("interpolated", "sharpened")),
        *(
            f"{damage[key]['ERGAS']:.2f}" if key in damage else _MISSING
            for key in ("not corrected", "corrected")
        ),
    ]


def _command(folder: Path) -> str:
    """Return the command that makes a published run again."""
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    row, col, size, _ = record["ms_window"]
    command = f"python -m ipstudio.pipeline data/raw/{record['product']} --window {row} {col}"
    if size != RegionSettings().size:
        command += f" --size {size}"
    return command + (" --damage-test" if record.get("damage_test") else "")


def write_index(reports_folder: Path) -> Path:
    """Write ``README.md`` in the reports folder, with a row and a command for each report.

    Parameters
    ----------
    reports_folder : Path
        Folder of all published reports.

    Returns
    -------
    Path
        The written ``README.md``.
    """
    header = [
        "Report",
        "Region, MS pixels",
        "ERGAS, interpolated",
        "ERGAS, sharpened",
        "Damaged, not corrected",
        "Damaged, corrected",
    ]
    folders = [path.parent for path in sorted(reports_folder.glob("*/run.json"))]
    rows = [_row(folder) for folder in folders]
    lines = [
        "# Reports of the analysis-ready pipeline",
        "",
        "One run for each sensor, as the pipeline wrote it. ERGAS is the relative error over all "
        "bands (0 is best): the first two columns against the known answer of a degraded copy, the "
        "last two against the undamaged result.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
        "Each folder also holds all scores (`scores.csv`), the settings (`config.yaml`) and the "
        "complete record of the run (`run.json`). The GeoTIFF products are too large for the "
        "repository. With the satellite data in place, they are made again by:",
        "",
        "```bash",
        "python -m ipstudio.pipeline data/raw/<product> --window <row> <column> --damage-test",
        "```",
        "",
        "For example, these commands make the reports above again:",
        "",
        "```bash",
        *map(_command, folders),
        "```",
        "",
        "Without `--window`, the pipeline takes the middle of the scene, or a complete region "
        "elsewhere when the middle has missing data. `--full-scene` also sharpens the whole scene.",
        "",
    ]
    index = reports_folder / "README.md"
    index.write_text("\n".join(lines), encoding="utf-8")
    return index
