"""Run the notebooks from a clean kernel and store their outputs, leaving everything else as it is.

Each notebook runs in a fresh Python kernel with the notebooks folder as working directory, one
after the other (some hold whole tiles in memory). Only the outputs and execution counts change:
the notebook's metadata, its cells' metadata and its layout on disk stay the same, so a rerun
shows up in a diff as new outputs only. A notebook that fails is left unchanged on disk and the
script reports the cell that failed.

Examples::

    python scripts/run_notebooks.py
    python scripts/run_notebooks.py notebooks/07_pan_sharpening.ipynb
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = REPO_ROOT / "notebooks"


def run(path: Path, timeout: int) -> float:
    """Execute one notebook and write its new outputs back; return the seconds it took."""
    original = json.loads(path.read_text(encoding="utf-8"))
    notebook = nbformat.reads(json.dumps(original), as_version=4)
    start = time.perf_counter()
    client = NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
        record_timing=False,
    )
    client.execute()
    seconds = time.perf_counter() - start
    # Keep the stored notebook's own metadata; take only what running it produced.
    for stored, ran in zip(original["cells"], notebook.cells, strict=True):
        if stored["cell_type"] == "code":
            stored["outputs"] = nbformat.from_dict(ran).get("outputs", [])
            stored["execution_count"] = ran.get("execution_count")
    path.write_text(_as_stored(original), encoding="utf-8")
    return seconds


def _as_stored(notebook: dict) -> str:
    """Serialise as Jupyter and VS Code do (sorted keys, text split into lines)."""
    text = nbformat.writes(nbformat.from_dict(notebook), version=nbformat.NO_CONVERT)
    return text if text.endswith("\n") else text + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "notebooks",
        nargs="*",
        type=Path,
        help="Notebooks to run (default: every notebook in notebooks/, in order).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Longest a single cell may run, in seconds (default: 1800).",
    )
    args = parser.parse_args()
    paths = args.notebooks or sorted(NOTEBOOKS.glob("*.ipynb"))
    failed = []
    for index, path in enumerate(paths, 1):
        print(f"[{index}/{len(paths)}] {path.name} ...", flush=True)
        try:
            print(f"    done in {run(path.resolve(), args.timeout):.0f} s", flush=True)
        except CellExecutionError as error:
            failed.append(path.name)
            print(f"    FAILED, left unchanged:\n{error}", flush=True)
    if failed:
        print(f"Failed: {', '.join(failed)}")
        return 1
    print("All notebooks ran.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
