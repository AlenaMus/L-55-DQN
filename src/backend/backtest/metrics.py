"""Backtest performance metrics (PRD 2 §2.5)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.backend.utils._typing import FloatArr

_TRADING_DAYS = 252.0


@dataclass
class BacktestMetrics:
    """Bundle of standard performance numbers."""

    total_return: float
    sharpe: float
    max_drawdown: float
    win_rate: float


def total_return(equity: FloatArr) -> float:
    """Compute ``(equity_end / equity_start) − 1``.

    Args:
        equity: 1-D equity curve (length ≥ 2).

    Returns:
        Fractional total return (e.g., ``0.12`` for +12%).
    """
    if equity.size < 2 or equity[0] <= 0.0:
        return 0.0
    return float(equity[-1] / equity[0] - 1.0)


def sharpe(equity: FloatArr, periods_per_year: float = _TRADING_DAYS) -> float:
    """Annualized Sharpe ratio with ``r_f = 0``.

    Args:
        equity: Equity curve.
        periods_per_year: 252 for daily bars, 12 for monthly, etc.

    Returns:
        Sharpe ratio. Returns 0.0 when the curve has no variability.
    """
    if equity.size < 3:
        return 0.0
    rets = np.diff(equity) / np.where(equity[:-1] == 0.0, 1.0, equity[:-1])
    mu = float(np.mean(rets))
    sd = float(np.std(rets, ddof=0))
    if sd <= 1e-12 or math.isnan(sd):
        return 0.0
    return float(mu / sd * math.sqrt(periods_per_year))


def max_drawdown(equity: FloatArr) -> float:
    """Worst peak-to-trough drop on the equity curve, as a positive fraction.

    Args:
        equity: Equity curve.

    Returns:
        Drawdown in ``[0.0, 1.0]`` (e.g., ``0.30`` means -30%).
    """
    if equity.size < 2:
        return 0.0
    peaks = np.maximum.accumulate(equity)
    safe = np.where(peaks <= 0.0, 1.0, peaks)
    dd = (peaks - equity) / safe
    return float(np.max(dd))


def win_rate(n_trades: int, n_wins: int) -> float:
    """Closed-trade hit ratio.

    Args:
        n_trades: Total number of closed (round-trip) trades.
        n_wins: Trades with positive realised PnL.

    Returns:
        ``n_wins / n_trades`` if any trades, else 0.0.
    """
    if n_trades <= 0:
        return 0.0
    return float(n_wins / n_trades)


def compute_all(
    equity: FloatArr,
    n_trades: int,
    n_wins: int,
    periods_per_year: float = _TRADING_DAYS,
) -> BacktestMetrics:
    """Compute every metric and bundle them into a :class:`BacktestMetrics`.

    Args:
        equity: 1-D equity curve recorded by the backtester.
        n_trades: Total round-trip trades.
        n_wins: Round-trip trades with positive PnL.
        periods_per_year: Annualization factor for Sharpe.

    Returns:
        Populated :class:`BacktestMetrics` with no NaNs (NaNs are coerced to 0).
    """
    tr = total_return(equity)
    sh = sharpe(equity, periods_per_year)
    dd = max_drawdown(equity)
    wr = win_rate(n_trades, n_wins)
    for v in (tr, sh, dd, wr):
        if math.isnan(v):  # pragma: no cover - guarded by upstream coercions
            raise ValueError("metric returned NaN; check equity curve sanity")
    return BacktestMetrics(total_return=tr, sharpe=sh, max_drawdown=dd, win_rate=wr)
