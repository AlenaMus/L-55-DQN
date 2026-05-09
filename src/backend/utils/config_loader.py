"""Loader for ``config/setup.json`` and ``config/rate_limits.json``.

The loader returns plain dicts so downstream modules can pluck the keys they
need without coupling to a config schema class. Files are read once and
cached in process memory.
"""
from __future__ import annotations

import json
from typing import Any

from src.backend.utils.exceptions import ConfigError
from src.backend.utils.paths import config_dir

_SETUP_CACHE: dict[str, Any] | None = None
_RATE_LIMITS_CACHE: dict[str, Any] | None = None


def load_setup(force_reload: bool = False) -> dict[str, Any]:
    """Read ``config/setup.json`` and return its contents as a dict.

    Args:
        force_reload: When True, bypass the in-memory cache.

    Returns:
        The full setup config dict (data/env/model/training/inference/ui).

    Raises:
        ConfigError: If the file is missing or not valid JSON.
    """
    global _SETUP_CACHE
    if _SETUP_CACHE is not None and not force_reload:
        return _SETUP_CACHE
    path = config_dir() / "setup.json"
    if not path.exists():
        raise ConfigError(f"setup.json not found at {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            cfg: dict[str, Any] = json.load(f)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"setup.json is not valid JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ConfigError("setup.json top level must be an object")
    _SETUP_CACHE = cfg
    return cfg


def load_rate_limits(force_reload: bool = False) -> dict[str, Any]:
    """Read ``config/rate_limits.json`` and return its contents as a dict.

    Args:
        force_reload: When True, bypass the in-memory cache.

    Returns:
        Dict with the ``yfinance`` sub-section as documented in PRD 1 §2.4.

    Raises:
        ConfigError: If the file is missing or not valid JSON.
    """
    global _RATE_LIMITS_CACHE
    if _RATE_LIMITS_CACHE is not None and not force_reload:
        return _RATE_LIMITS_CACHE
    path = config_dir() / "rate_limits.json"
    if not path.exists():
        raise ConfigError(f"rate_limits.json not found at {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            cfg: dict[str, Any] = json.load(f)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"rate_limits.json is not valid JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ConfigError("rate_limits.json top level must be an object")
    _RATE_LIMITS_CACHE = cfg
    return cfg


def get_section(section: str) -> dict[str, Any]:
    """Return one top-level section of ``setup.json`` (e.g. ``"training"``).

    Args:
        section: Top-level key of setup.json.

    Returns:
        The sub-dict.

    Raises:
        ConfigError: If the section is missing.
    """
    cfg = load_setup()
    if section not in cfg:
        raise ConfigError(f"setup.json missing section '{section}'")
    val = cfg[section]
    if not isinstance(val, dict):
        raise ConfigError(f"setup.json section '{section}' is not an object")
    return val
