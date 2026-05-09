"""Backtest metrics: non-NaN, well-defined behavior."""
from __future__ import annotations

import math

import numpy as np

from src.backend.backtest.metrics import BacktestMetrics, compute_all, max_drawdown, sharpe, total_return


def test_total_return_basic() -> None:
    """Equity from 100 -> 120 has 20% return."""
    eq = np.array([100.0, 110.0, 120.0])
    assert math.isclose(total_return(eq), 0.2, rel_tol=1e-9)


def test_max_drawdown_basic() -> None:
    """A 100 -> 120 -> 90 curve has 25% drawdown from the peak of 120."""
    eq = np.array([100.0, 120.0, 90.0])
    dd = max_drawdown(eq)
    assert math.isclose(dd, 0.25, rel_tol=1e-9)


def test_sharpe_returns_finite() -> None:
    """Sharpe of a non-degenerate curve is finite."""
    rng = np.random.default_rng(0)
    eq = 100 + np.cumsum(rng.normal(0.01, 0.1, size=200))
    s = sharpe(eq)
    assert math.isfinite(s)


def test_compute_all_no_nan() -> None:
    """Bundled metrics are non-NaN even on a flat curve."""
    eq = np.full(50, 100.0)
    m: BacktestMetrics = compute_all(eq, n_trades=0, n_wins=0)
    for v in (m.total_return, m.sharpe, m.max_drawdown, m.win_rate):
        assert not math.isnan(v)
