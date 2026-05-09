"""Checkpoint save/load with ``(ticker, start, end)`` cache key (PRD 2 §2.4).

Weights are saved on CPU for portability and reloaded onto ``cuda:0``.
Metadata (seed, hyperparams, best metrics, Vscore stats) lives in a sibling
``models/_meta/{...}_meta.json``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.backend.utils.exceptions import CheckpointNotFound
from src.backend.utils.paths import checkpoint_path, meta_path

# torch.compile wraps the model and prefixes every parameter key with
# ``_orig_mod.`` in state_dict(). We strip that prefix at save time so
# checkpoints stay portable; load also strips defensively for any files
# saved before this fix landed.
_COMPILE_PREFIX = "_orig_mod."


def _strip_compile_prefix(state: dict[str, Any]) -> dict[str, Any]:
    """Remove the ``_orig_mod.`` torch.compile prefix from every key."""
    return {(k[len(_COMPILE_PREFIX):] if k.startswith(_COMPILE_PREFIX) else k): v
            for k, v in state.items()}


def has_checkpoint(ticker: str, start: str, end: str) -> bool:
    """Return True if both weights and meta exist for the cache key.

    Args:
        ticker: Uppercase ticker symbol.
        start: ISO start.
        end: ISO end.

    Returns:
        True iff the ``.pt`` and ``meta.json`` files are both present.
    """
    return checkpoint_path(ticker, start, end).exists() and meta_path(ticker, start, end).exists()


def save(
    model: nn.Module,
    ticker: str,
    start: str,
    end: str,
    meta: dict[str, Any],
) -> tuple[Path, Path]:
    """Save weights to ``.pt`` and metadata to ``meta.json``.

    Args:
        model: The trained Q-network. Its ``state_dict`` is moved to CPU.
        ticker: Uppercase ticker symbol.
        start: ISO start date.
        end: ISO end date.
        meta: Free-form dict; only JSON-serializable types should be present.

    Returns:
        Tuple ``(weights_path, meta_path)``.
    """
    pt = checkpoint_path(ticker, start, end)
    mj = meta_path(ticker, start, end)
    raw = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    state = _strip_compile_prefix(raw)
    torch.save(state, pt)
    with mj.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return pt, mj


def load(model: nn.Module, ticker: str, start: str, end: str, device: str = "cuda:0") -> dict[str, Any]:
    """Load weights into ``model`` and return the metadata dict.

    Args:
        model: A freshly constructed Q-network of matching architecture.
        ticker: Uppercase ticker symbol.
        start: ISO start.
        end: ISO end.
        device: Target device the model lives on.

    Returns:
        The meta dict read from ``meta.json``.

    Raises:
        CheckpointNotFound: If either file is missing.
    """
    pt = checkpoint_path(ticker, start, end)
    mj = meta_path(ticker, start, end)
    if not pt.exists() or not mj.exists():
        raise CheckpointNotFound(
            f"No checkpoint for ({ticker}, {start}, {end}); expected {pt.name} + {mj.name}"
        )
    state = torch.load(pt, map_location="cpu")
    state = _strip_compile_prefix(state)
    model.load_state_dict(state)
    model.to(device)
    with mj.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise CheckpointNotFound(f"Malformed meta JSON at {mj}")
    return meta


def update_meta(ticker: str, start: str, end: str, patch: dict[str, Any]) -> dict[str, Any]:
    """Read meta JSON, deep-merge ``patch``, write it back.

    Args:
        ticker: Uppercase ticker symbol.
        start: ISO start.
        end: ISO end.
        patch: Keys to add/overwrite at the top level.

    Returns:
        The updated meta dict.

    Raises:
        CheckpointNotFound: If the meta file is missing.
    """
    mj = meta_path(ticker, start, end)
    if not mj.exists():
        raise CheckpointNotFound(f"meta.json not found at {mj}")
    with mj.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise CheckpointNotFound(f"Malformed meta JSON at {mj}")
    meta.update(patch)
    with mj.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return meta
