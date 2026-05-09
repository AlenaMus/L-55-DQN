"""Tests for soft-update formula and ε-decay endpoints."""
from __future__ import annotations

import torch
from torch import nn

from src.backend.training.epsilon_schedule import EpsilonSchedule
from src.backend.training.target_network import hard_update, make_target, soft_update


def _two_linear() -> tuple[nn.Module, nn.Module]:
    """Build a tiny pair of identical Linear modules with controlled weights.

    Returns:
        Tuple ``(online, target)``.
    """
    torch.manual_seed(0)
    online = nn.Linear(4, 2, bias=False)
    target = make_target(online)
    return online, target


def test_soft_update_formula() -> None:
    """``θ⁻ ← τ·θ + (1-τ)·θ⁻`` to numerical precision."""
    online, target = _two_linear()
    # Snapshot before
    w_t_before = target.weight.detach().clone()
    # Mutate online weights
    with torch.no_grad():
        online.weight.add_(torch.ones_like(online.weight))
    tau = 0.1
    soft_update(target, online, tau=tau)
    expected = tau * online.weight + (1 - tau) * w_t_before
    assert torch.allclose(target.weight, expected, atol=1e-7)


def test_hard_update_copies_exactly() -> None:
    """Hard update assigns θ⁻ ← θ exactly."""
    online, target = _two_linear()
    with torch.no_grad():
        online.weight.add_(0.5)
    hard_update(target, online)
    assert torch.equal(target.weight, online.weight)


def test_epsilon_schedule_endpoints() -> None:
    """ε(0) = eps_start; ε(decay_end) = eps_end; flat afterwards."""
    sched = EpsilonSchedule(eps_start=1.0, eps_end=0.05, total_episodes=100, decay_fraction=0.5)
    assert abs(sched.value(0) - 1.0) < 1e-9
    assert abs(sched.value(50) - 0.05) < 1e-9
    assert abs(sched.value(99) - 0.05) < 1e-9
    # Midway through the decay window: linear interpolation.
    mid = sched.value(25)
    assert abs(mid - (1.0 + 0.5 * (0.05 - 1.0))) < 1e-9


def test_epsilon_schedule_validates() -> None:
    """Constructor enforces ranges (eps_start >= eps_end, total>0, frac in (0,1])."""
    import pytest
    with pytest.raises(ValueError):
        EpsilonSchedule(eps_start=0.1, eps_end=0.5, total_episodes=10)
    with pytest.raises(ValueError):
        EpsilonSchedule(total_episodes=0)
    with pytest.raises(ValueError):
        EpsilonSchedule(decay_fraction=1.5)
