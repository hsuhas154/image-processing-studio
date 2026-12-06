"""Well-known project folders.

The data folder can be relocated with the ``IPSTUDIO_DATA_DIR`` environment variable (used by
the Docker image to mount data from the host).
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["CONFIG_DIR", "DATA_DIR", "EXPERIMENTS_DIR", "PROCESSED_DIR", "RAW_DIR", "REPO_ROOT"]

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs"
DATA_DIR = Path(os.environ.get("IPSTUDIO_DATA_DIR", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
