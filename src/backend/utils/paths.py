"""Filesystem path helpers.

Centralizes every well-known location the backend touches: config files,
parquet/csv data, model weights and meta JSON. All paths are absolute and
anchored at the repository root.
"""
from __future__ import annotations

from pathlib import Path

# The repo root is three levels above this file:
#   src/backend/utils/paths.py  ->  src/backend/utils  ->  src/backend  ->  src  ->  root
_REPO_ROOT = Path(__file__).resolve().parents[3]


def repo_root() -> Path:
    """Return the absolute path to the repository root.

    Returns:
        Path pointing at ``L-55-DQN/`` regardless of caller cwd.
    """
    return _REPO_ROOT


def config_dir() -> Path:
    """Return the directory holding ``setup.json`` and ``rate_limits.json``.

    Returns:
        Path to ``L-55-DQN/config/``.
    """
    return _REPO_ROOT / "config"


def data_raw_dir() -> Path:
    """Return the directory used for the parquet/CSV data cache.

    Returns:
        Path to ``L-55-DQN/data/raw/`` (created if missing).
    """
    p = _REPO_ROOT / "data" / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    """Return the directory holding trained model weights.

    Returns:
        Path to ``L-55-DQN/models/`` (created if missing).
    """
    p = _REPO_ROOT / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_meta_dir() -> Path:
    """Return the directory holding training/backtest meta JSON files.

    Returns:
        Path to ``L-55-DQN/models/_meta/`` (created if missing).
    """
    p = models_dir() / "_meta"
    p.mkdir(parents=True, exist_ok=True)
    return p


def parquet_path(ticker: str, start: str, end: str) -> Path:
    """Return the canonical parquet cache path for one (ticker, start, end).

    Args:
        ticker: Uppercase ticker symbol.
        start: ISO ``YYYY-MM-DD`` start date.
        end: ISO ``YYYY-MM-DD`` end date.

    Returns:
        Path inside ``data/raw/`` ending in ``.parquet``.
    """
    return data_raw_dir() / f"{ticker}_{start}_{end}.parquet"


def csv_fallback_path(ticker: str) -> Path:
    """Return the per-ticker CSV fallback path.

    Args:
        ticker: Uppercase ticker symbol.

    Returns:
        Path ``data/raw/{ticker}.csv``. May or may not exist.
    """
    return data_raw_dir() / f"{ticker}.csv"


def checkpoint_path(ticker: str, start: str, end: str) -> Path:
    """Return the trained-weights ``.pt`` path for one (ticker, start, end).

    Args:
        ticker: Uppercase ticker symbol.
        start: ISO start date.
        end: ISO end date.

    Returns:
        Path ``models/{ticker}_{start}_{end}_dueling_dqn.pt``.
    """
    return models_dir() / f"{ticker}_{start}_{end}_dueling_dqn.pt"


def meta_path(ticker: str, start: str, end: str) -> Path:
    """Return the meta JSON path matching a checkpoint.

    Args:
        ticker: Uppercase ticker symbol.
        start: ISO start date.
        end: ISO end date.

    Returns:
        Path ``models/_meta/{ticker}_{start}_{end}_meta.json``.
    """
    return models_meta_dir() / f"{ticker}_{start}_{end}_meta.json"
