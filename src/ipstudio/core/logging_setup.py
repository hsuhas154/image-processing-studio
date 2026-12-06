"""Structured logging.

Two outputs are configured on the package logger ``ipstudio``:

* a concise, human-readable console handler;
* an optional JSON-lines file handler (one JSON object per record) for experiment logs, which
  can be loaded directly with ``pandas.read_json(path, lines=True)``.

Structured fields are attached with :func:`log_event`, for example::

    log_event(logger, "stage finished", stage="wiener", runtime_s=0.42, psnr_db=31.7)

The module is named ``logging_setup`` (not ``logging``) so it can never shadow the standard
library module.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["JsonLinesFormatter", "configure_logging", "get_logger", "log_event"]

PACKAGE_LOGGER = "ipstudio"
_HANDLER_TAG = "_ipstudio_handler"


class JsonLinesFormatter(logging.Formatter):
    """Format log records as single-line JSON objects including structured fields."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize ``record`` with timestamp, level, logger, message and extra fields."""
        payload: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}) or {})
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=_json_default)


class _ConsoleFormatter(logging.Formatter):
    """Human-readable formatter that appends structured fields as ``key=value`` pairs."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        fields = getattr(record, "fields", None)
        if not fields:
            return base
        extras = " ".join(f"{k}={_short(v)}" for k, v in fields.items())
        return f"{base} | {extras}"


def get_logger(name: str) -> logging.Logger:
    """Return a logger in the ``ipstudio`` hierarchy (``ipstudio.<name>``)."""
    if name == PACKAGE_LOGGER or name.startswith(PACKAGE_LOGGER + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{PACKAGE_LOGGER}.{name}")


def log_event(
    logger: logging.Logger, message: str, level: int = logging.INFO, **fields: Any
) -> None:
    """Log ``message`` with structured ``fields`` attached to the record."""
    logger.log(level, message, extra={"fields": fields})


def configure_logging(
    level: int | str = "INFO",
    log_file: str | Path | None = None,
    *,
    console: bool = True,
) -> logging.Logger:
    """Configure the package logger. Safe to call repeatedly (handlers are replaced).

    Parameters
    ----------
    level : int or str
        Logging level for the package logger.
    log_file : str or Path, optional
        Path of a JSON-lines file to append records to. Parent folders are created.
    console : bool
        Whether to log to standard error.

    Returns
    -------
    logging.Logger
        The configured ``ipstudio`` logger.
    """
    logger = logging.getLogger(PACKAGE_LOGGER)
    logger.setLevel(level)
    logger.propagate = False
    for handler in [h for h in logger.handlers if getattr(h, _HANDLER_TAG, False)]:
        logger.removeHandler(handler)
        handler.close()

    if console:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(
            _ConsoleFormatter(
                "%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S"
            )
        )
        setattr(stream, _HANDLER_TAG, True)
        logger.addHandler(stream)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(JsonLinesFormatter())
        setattr(file_handler, _HANDLER_TAG, True)
        logger.addHandler(file_handler)

    return logger


def _json_default(value: Any) -> Any:
    """Make numpy scalars, arrays, paths and tuples JSON serializable."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 64 else f"<array shape={value.shape}>"
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def _short(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}"
    if isinstance(value, np.ndarray):
        return f"<array {value.shape}>"
    return str(value)
