"""Vscore tests: clamp, degenerate stats, monotonicity."""
from __future__ import annotations

from src.backend.inference.vscore import VscoreStats, compute


def test_vscore_basic_normalization() -> None:
    """maxQ at the midpoint of the running range yields ~50."""
    stats = VscoreStats(q_max_min=0.0, q_max_max=10.0)
    assert abs(compute(5.0, stats) - 50.0) < 1e-6


def test_vscore_clamps_above_and_below() -> None:
    """Values outside [min, max] are clamped to [0, 100]."""
    stats = VscoreStats(q_max_min=0.0, q_max_max=10.0)
    assert compute(-5.0, stats) == 0.0
    assert compute(15.0, stats) == 100.0


def test_vscore_degenerate_returns_50() -> None:
    """When min == max, return a neutral 50."""
    stats = VscoreStats(q_max_min=3.0, q_max_max=3.0)
    assert abs(compute(7.0, stats) - 50.0) < 1e-6
