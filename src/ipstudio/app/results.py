"""Saved results in ``experiments/results``: what each folder is, and how to show it.

Every pipeline run and every study writes a folder named ``<YYYYmmdd_HHMMSS>_<kind>``. A pipeline
run holds ``run.json``, ``scores.csv`` and ``report.md``; a study holds tables (CSV, JSON) and
figures (PNG). Nothing here depends on Streamlit, so it is tested on its own.
"""

from __future__ import annotations

import ast
import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ipstudio.core.paths import REPO_ROOT

__all__ = [
    "SavedResult",
    "list_results",
    "pipeline_summary",
    "report_blocks",
    "study_script",
]

_STAMP = re.compile(r"^(\d{8}_\d{6})_(.+)$")
_IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
#: Study kinds (the start of a folder's name after its time stamp) and the script that makes them.
_SCRIPTS = {
    "restoration": "restoration_study.py",
    "features": "features_study.py",
    "registration": "registration_study.py",
    "fusion": "fusion_study.py",
    "pansharpening": "pansharpening_study.py",
}


@dataclass(frozen=True)
class SavedResult:
    """One folder of saved results."""

    folder: Path
    created: datetime
    kind: str

    @property
    def is_pipeline_run(self) -> bool:
        """Whether the folder is a run of the analysis-ready pipeline."""
        return all((self.folder / n).is_file() for n in ("run.json", "report.md"))

    @property
    def label(self) -> str:
        """Short name for menus: when it was saved, and what it is."""
        return f"{self.created:%Y-%m-%d %H:%M:%S}  {self.kind}"


def list_results(root: Path) -> list[SavedResult]:
    """Every result folder under ``root``, the newest first; other files are ignored."""
    if not root.is_dir():
        return []
    found = []
    for folder in root.iterdir():
        match = _STAMP.match(folder.name)
        if folder.is_dir() and match:
            created = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
            found.append(SavedResult(folder, created, match.group(2)))
    return sorted(found, key=lambda r: r.created, reverse=True)


def pipeline_summary(folder: Path) -> dict[str, Any]:
    """Region, time and headline scores of a saved pipeline run, for a table of runs."""
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    row, col, height, width = record["ms_window"]
    summary: dict[str, Any] = {
        "product": record["product"],
        "region": f"{height} x {width} from ({row}, {col})",
        "seconds": record.get("seconds"),
    }
    with (folder / "scores.csv").open(encoding="utf-8", newline="") as handle:
        for line in csv.DictReader(handle):
            if (line["scale"], line["score"]) == ("reduced", "ERGAS"):
                summary["ERGAS interpolated"] = float(line["interpolated"])
                summary["ERGAS sharpened"] = float(line["sharpened"])
    damage = (record.get("damage_test") or {}).get("scores_against_the_clean_result", {})
    for key in ("not corrected", "corrected"):
        summary[f"damaged, {key}"] = damage[key]["ERGAS"] if key in damage else None
    return summary


def report_blocks(text: str) -> list[tuple[str, str]]:
    """Split a report into ``("text", markdown)`` and ``("image", relative path)`` blocks.

    An app cannot show the report's images from their relative links, so they are taken out and
    shown on their own, in place. Headings move down one level, below the page's own title.
    """
    blocks: list[tuple[str, str]] = []
    lines: list[str] = []
    for line in text.splitlines():
        match = _IMAGE.match(line)
        if match:
            if "".join(lines).strip():
                blocks.append(("text", "\n".join(lines).strip()))
            lines = []
            blocks.append(("image", match.group(2)))
        else:
            lines.append("#" + line if line.startswith("#") else line)
    if "".join(lines).strip():
        blocks.append(("text", "\n".join(lines).strip()))
    return blocks


def study_script(kind: str) -> tuple[str, str] | None:
    """Return the script that makes a study, and the first line of its description."""
    name = next((s for k, s in _SCRIPTS.items() if kind.startswith(k)), None)
    if name is None:
        return None
    path = REPO_ROOT / "scripts" / name
    if not path.is_file():
        return f"scripts/{name}", ""
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    return f"scripts/{name}", doc.split("\n\n")[0].replace("\n", " ")
