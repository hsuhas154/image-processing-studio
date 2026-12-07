"""Provenance recorded next to every generated product: what code, when, with which settings."""

from __future__ import annotations

import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ipstudio import __version__
from ipstudio.core.paths import REPO_ROOT

__all__ = ["git_revision", "provenance"]


def git_revision(repo: Path = REPO_ROOT) -> str | None:
    """Short commit hash of the working tree, suffixed ``-dirty`` if it has local changes."""
    try:
        revision = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{revision}-dirty" if dirty else revision


def provenance(**extra: Any) -> dict[str, Any]:
    """Timestamp, package version, git revision and Python version, plus ``extra`` fields."""
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ipstudio_version": __version__,
        "git_revision": git_revision(),
        "python": platform.python_version(),
        **extra,
    }
