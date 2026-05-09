"""Target network update helpers (PRD 2 §2.4)."""
from __future__ import annotations

import copy

import torch
from torch import nn


def make_target(model: nn.Module) -> nn.Module:
    """Deep-copy ``model`` and freeze gradient computation on the copy.

    Args:
        model: The online Q-network.

    Returns:
        A frozen target network of identical architecture and weights.
    """
    target = copy.deepcopy(model)
    for p in target.parameters():
        p.requires_grad_(False)
    target.eval()
    return target


@torch.no_grad()
def soft_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    """Polyak update: ``θ⁻ ← τ·θ + (1 − τ)·θ⁻``.

    Args:
        target: Frozen target network (modified in place).
        online: The currently trained online network.
        tau: Mix-in factor in ``(0, 1]``; smaller is slower.
    """
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must be in (0, 1]; got {tau}")
    for tp, op in zip(target.parameters(), online.parameters()):
        tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)


@torch.no_grad()
def hard_update(target: nn.Module, online: nn.Module) -> None:
    """Hard copy: ``θ⁻ ← θ`` (used every N steps when configured).

    Args:
        target: Frozen target network (modified in place).
        online: Currently trained online network.
    """
    for tp, op in zip(target.parameters(), online.parameters()):
        tp.data.copy_(op.data)
