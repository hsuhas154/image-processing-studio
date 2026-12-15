r"""Copy pipeline reports into docs/reports, small enough for the repository.

The GeoTIFF products stay behind; the figures become JPEG. A sensor's earlier report is replaced.

Example::

    python scripts/publish_reports.py experiments/results/*_pipeline_*
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ipstudio.core.paths import REPO_ROOT
from ipstudio.pipeline.publish import publish_report, write_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="Run folders, the newest last.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "docs" / "reports",
        help="Folder of published reports (default: docs/reports).",
    )
    args = parser.parse_args()

    for run in args.runs:
        print(f"wrote {publish_report(run, args.out)}")
    print(f"wrote {write_index(args.out)}")


if __name__ == "__main__":
    main()
