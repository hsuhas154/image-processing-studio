"""Experiments page: browse what the pipeline and the studies saved in ``experiments/results``.

* **Pipeline runs**: a table of every saved run, one run's full report, and two runs side by
  side (their scores and what each stage found).
* **Studies**: the tables and figures each study script wrote, with the script that makes them.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from ipstudio.app.results import (
    SavedResult,
    list_results,
    pipeline_summary,
    report_blocks,
    study_script,
)
from ipstudio.core.paths import EXPERIMENTS_DIR

RESULTS = EXPERIMENTS_DIR / "results"
KINDS = ("Pipeline runs", "Studies")
#: Larger saved products are pointed to instead of offered for download.
DOWNLOAD_LIMIT_MB = 200


def render() -> None:
    """Draw the Experiments page."""
    st.title("Experiments")
    saved = list_results(RESULTS)
    runs = [r for r in saved if r.is_pipeline_run]
    studies = [r for r in saved if not r.is_pipeline_run]
    if not saved:
        st.info(
            "Nothing saved yet. Save a run on the Pipeline page, or run "
            "`python -m ipstudio.pipeline` or one of the study scripts."
        )
        return
    show = st.sidebar.radio(
        "Show",
        KINDS,
        captions=[f"{len(runs)} saved", f"{len(studies)} saved"],
    )
    if show == KINDS[0]:
        _pipeline_runs(runs)
    else:
        _studies(studies)


def _pipeline_runs(runs: list[SavedResult]) -> None:
    if not runs:
        st.info("No pipeline runs saved yet: use 'Save run' on the Pipeline page.")
        return
    table = pd.DataFrame([{"saved": r.created, **pipeline_summary(r.folder)} for r in runs])
    # A run saved without the damage test has no damage scores: say so instead of "None".
    for column in ("damaged, not corrected", "damaged, corrected"):
        table[column] = [_two_places(v) for v in table[column]]
    st.subheader("Saved runs")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "saved": st.column_config.DatetimeColumn("Saved", format="YYYY-MM-DD HH:mm:ss"),
            "seconds": st.column_config.NumberColumn("Seconds", format="%.0f"),
            **{
                c: st.column_config.NumberColumn(format="%.2f")
                for c in table.columns
                if c.startswith("ERGAS")
            },
        },
    )
    st.caption(
        "ERGAS: relative error over all bands, 0 is best. Interpolated and sharpened against "
        "the known answer of a degraded copy; damaged against the undamaged result "
        "(no test: the run was saved without the damage test)."
    )

    labels = {r.label: r for r in runs}
    sb = st.sidebar
    chosen = labels[sb.selectbox("Run", list(labels))]
    other = sb.selectbox("Compare with", ["(none)", *[k for k in labels if k != chosen.label]])
    if other != "(none)":
        _compare(chosen, labels[other])
    _report(chosen)


def _report(run: SavedResult) -> None:
    st.subheader(f"Report: {run.folder.name}")
    text = (run.folder / "report.md").read_text(encoding="utf-8")
    for kind, content in report_blocks(text):
        if kind == "image":
            path = run.folder / content
            if path.is_file():
                st.image(str(path), width="stretch")
            else:
                st.caption(f"Missing figure: {content}")
        else:
            st.markdown(content)

    st.markdown("#### Files")
    for path in sorted(run.folder.rglob("*")):
        if not path.is_file() or path.parent.name == "figures":
            continue
        size_mb = path.stat().st_size / 1e6
        name = path.relative_to(run.folder).as_posix()
        if size_mb <= DOWNLOAD_LIMIT_MB:
            st.download_button(
                f"{name} ({size_mb:.1f} MB)",
                path.read_bytes,
                file_name=path.name,
                key=f"download_{run.folder.name}_{name}",
            )
        else:
            st.caption(f"{name} ({size_mb:.0f} MB): {path}")


def _compare(first: SavedResult, second: SavedResult) -> None:
    st.subheader("Two runs side by side")
    names = (first.label, second.label)
    scores = [pd.read_csv(r.folder / "scores.csv") for r in (first, second)]
    merged = scores[0][["scale", "score", "best", "interpolated", "sharpened"]].merge(
        scores[1][["scale", "score", "interpolated", "sharpened"]],
        on=["scale", "score"],
        how="outer",
        suffixes=(" (1)", " (2)"),
    )
    st.markdown(f"(1) {names[0]} &nbsp; (2) {names[1]}")
    st.dataframe(
        merged,
        hide_index=True,
        width="stretch",
        column_config={
            c: st.column_config.NumberColumn(format="%.3f")
            for c in merged.columns
            if c.startswith(("interpolated", "sharpened"))
        },
    )
    records = [
        json.loads((r.folder / "run.json").read_text(encoding="utf-8")) for r in (first, second)
    ]
    found = [{s["key"]: s for s in r["stages"]} for r in records]
    # A static table wraps the findings, which are sentences, so both runs read side by side.
    st.table(
        pd.DataFrame(
            [
                {
                    "Stage": f"{key} {found[0][key]['title']}",
                    "(1)": _finding(found[0].get(key)),
                    "(2)": _finding(found[1].get(key)),
                }
                for key in found[0]
            ]
        ),
        hide_index=True,
    )
    st.divider()


def _two_places(value: float | None) -> str:
    """Format a damage score with two decimals, or as ``no test`` when the run has none."""
    return "no test" if value is None or pd.isna(value) else f"{value:.2f}"


def _finding(stage: dict | None) -> str:
    """Format one stage of a saved run as ``result: finding``, or a dash when it is missing."""
    if stage is None:
        return "-"
    return f"**{stage['status']}**: {stage['summary']}"


def _studies(studies: list[SavedResult]) -> None:
    if not studies:
        st.info("No studies saved yet. The scripts in scripts/ write them.")
        return
    kinds = sorted({s.kind for s in studies})
    sb = st.sidebar
    kind = sb.selectbox(
        "Study", kinds, format_func=lambda k: f"{k} ({sum(s.kind == k for s in studies)})"
    )
    of_kind = {s.label: s for s in studies if s.kind == kind}
    chosen = of_kind[sb.selectbox("Saved", list(of_kind))]

    st.subheader(kind.replace("_", " "))
    script = study_script(kind)
    if script is not None:
        command, description = script
        if description:
            st.markdown(description)
        st.caption(f"Made by `python {command}`; folder `{chosen.folder.name}`.")

    files = sorted(p for p in chosen.folder.iterdir() if p.is_file())
    for path in (p for p in files if p.suffix == ".png"):
        st.image(str(path), caption=path.name, width="stretch")
    for path in (p for p in files if p.suffix == ".csv"):
        table = pd.read_csv(path)
        st.markdown(f"**{path.name}** ({len(table)} rows)")
        st.dataframe(table, hide_index=True, width="stretch", height=min(400, 35 * len(table) + 38))
        st.download_button(
            f"Download {path.name}", path.read_bytes, file_name=path.name, key=f"csv_{path}"
        )
    for path in (p for p in files if p.suffix == ".json"):
        st.markdown(f"**{path.name}**")
        st.json(json.loads(path.read_text(encoding="utf-8")), expanded=False)
