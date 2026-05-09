"""Greedy backtest of a trained Dueling DQN on the held-out test split (PRD 2 §2.5).

Uses ``ε = 0`` and runs every Q-evaluation in
``torch.inference_mode() + autocast(bf16)`` for throughput.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.backend.backtest.metrics import BacktestMetrics, compute_all
from src.backend.env.trading_env import TradingEnv
from src.backend.training.policy import greedy_action
from src.backend.utils._typing import FloatArr, IntArr
from src.backend.utils.config_loader import get_section
from src.backend.utils.device import amp_dtype_from_str, assert_cuda
from src.backend.utils.logger import get_logger

_log = get_logger("dqn.backtest")


@dataclass
class BacktestResult:
    """Output of :meth:`Backtester.run`."""

    metrics: BacktestMetrics
    equity_curve: FloatArr
    actions: IntArr
    q_max_min: float
    q_max_max: float
    n_trades: int
    n_wins: int
    extras: dict[str, float] = field(default_factory=dict)


class Backtester:
    """Plays a frozen policy on a single environment instance."""

    def __init__(self, model: nn.Module, env: TradingEnv) -> None:
        """Construct the backtester.

        Args:
            model: A trained Q-network already on ``cuda``.
            env: The trading environment to roll the policy on.
        """
        assert_cuda()
        self.model = model
        self.model.eval()
        self.env = env
        self.amp = amp_dtype_from_str(get_section("model").get("amp_dtype", "bf16"))
        self.device = torch.device("cuda:0")

    def run(self) -> BacktestResult:
        """Roll the policy until termination and compute metrics.

        Returns:
            A :class:`BacktestResult` with the equity curve, actions, Vscore
            running stats (``q_max_min`` / ``q_max_max``), and metric bundle.
        """
        obs = self.env.reset()
        equities: list[float] = []
        actions: list[int] = []
        q_maxes: list[float] = []
        done = False
        # Initial equity at t=0
        price0 = float(self.env.ohlcv["Close"].iloc[0])
        equities.append(self.env.portfolio.equity(price0))
        while not done:
            a, qv = greedy_action(self.model, obs, self.device, self.amp)
            actions.append(a)
            q_maxes.append(float(qv.max()))
            obs, _, done, info = self.env.step(a)
            equities.append(float(info["equity"]))
        eq = np.asarray(equities, dtype=np.float64)
        acts = np.asarray(actions, dtype=np.int64)
        n_trades = self.env.portfolio.n_trades
        n_wins = self.env.portfolio.n_wins
        metrics = compute_all(eq, n_trades, n_wins)
        q_arr = np.asarray(q_maxes, dtype=np.float64) if q_maxes else np.zeros(1)
        result = BacktestResult(
            metrics=metrics,
            equity_curve=eq,
            actions=acts,
            q_max_min=float(q_arr.min()),
            q_max_max=float(q_arr.max()),
            n_trades=n_trades,
            n_wins=n_wins,
            extras={"realised_pnl": float(self.env.portfolio.realised_pnl)},
        )
        _log.info(
            "backtest done: total_return=%.4f sharpe=%.3f mdd=%.3f wr=%.3f trades=%d",
            metrics.total_return,
            metrics.sharpe,
            metrics.max_drawdown,
            metrics.win_rate,
            n_trades,
        )
        return result


# Defensive import to keep mypy happy under strict.
_pd = pd
