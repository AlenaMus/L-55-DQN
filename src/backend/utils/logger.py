"""Project-wide logger factory.

Stdlib ``logging`` with a console handler **and** a rotating file handler
at ``logs/dqn-trader.log``. The file handler captures full tracebacks so
UI worker exceptions are recoverable after the toast fades.
"""
from __future__ import annotations

import logging
import os
import sys
from logging import Logger
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FMT = "%(asctime)s [%(levelname)-7s] %(name)s: %(message)s"
_DATEFMT = "%H:%M:%S"
_FILE_FMT = "%(asctime)s [%(levelname)-7s] %(name)s [%(threadName)s]: %(message)s"
_CONFIGURED: set[str] = set()
_LOG_FILE: Path | None = None


def _resolve_log_file() -> Path:
    """Return ``<project root>/logs/dqn-trader.log``; create the dir."""
    global _LOG_FILE
    if _LOG_FILE is not None:
        return _LOG_FILE
    root = Path(__file__).resolve().parents[3]
    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    _LOG_FILE = log_dir / "dqn-trader.log"
    return _LOG_FILE


def get_logger(name: str = "dqn") -> Logger:
    """Return a configured ``logging.Logger`` for ``name``.

    Attaches handlers at most once per logger name. Reads
    ``DQN_LOG_LEVEL`` (default ``INFO``) for both console and file.
    """
    logger = logging.getLogger(name)
    if name in _CONFIGURED:
        return logger
    level_name = os.environ.get("DQN_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)
    console = logging.StreamHandler(stream=sys.stderr)
    console.setFormatter(logging.Formatter(_FMT, datefmt=_DATEFMT))
    logger.addHandler(console)
    try:
        file_h = RotatingFileHandler(
            _resolve_log_file(), maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        file_h.setLevel(logging.DEBUG)  # always-on debug in the file
        file_h.setFormatter(logging.Formatter(_FILE_FMT, datefmt=_DATEFMT))
        logger.addHandler(file_h)
    except OSError:  # pragma: no cover
        pass
    logger.propagate = False
    _CONFIGURED.add(name)
    return logger
