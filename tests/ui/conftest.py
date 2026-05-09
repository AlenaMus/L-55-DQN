"""Common pytest fixtures for the UI test suite.

Headless tests use ``QT_QPA_PLATFORM=offscreen``; the env var is set in
the autouse fixture so contributors don't need to remember it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

# Ensure the project root is on sys.path so ``import src.*`` resolves.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@pytest.fixture(autouse=True, scope="session")
def _qt_offscreen() -> None:
    """Force the offscreen Qt platform plugin for headless test runs."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _drain_qthreads() -> Any:
    """After each test, drain pending Qt events and join any leftover QThreads.

    Without this, residual worker QThreads from prior tests interleave
    queued slot dispatch with the next test and can deadlock the event
    loop. We deliberately keep teardown short — 200 ms is enough for the
    workers used here.
    """
    yield
    try:
        from PyQt6.QtCore import QCoreApplication, QThread
        from PyQt6.QtWidgets import QApplication
    except Exception:  # noqa: BLE001
        return
    app = QApplication.instance() or QCoreApplication.instance()
    if app is None:
        return
    deadline_iters = 20
    for _ in range(deadline_iters):
        app.processEvents()
    # Best-effort join: PyQt6 doesn't expose enumerate-threads, so we let
    # the next test's processEvents loop reap any deleteLater'd objects.


@pytest.fixture
def mock_sdk() -> Any:
    """Provide a stub TradingSDK exposing the four methods + list_known_tickers."""
    state: dict[str, Any] = {"prepared": None, "trained": None, "backtested": None}

    def prepare_data(ticker: str, start: str, end: str) -> Any:
        import pandas as pd

        idx = pd.date_range(start=start, periods=20, freq="D")
        df = pd.DataFrame(
            {
                "Open": [10 + i for i in range(20)],
                "High": [11 + i for i in range(20)],
                "Low": [9 + i for i in range(20)],
                "Close": [10.5 + i for i in range(20)],
                "Volume": [1_000_000] * 20,
            },
            index=idx,
        )
        prepared = SimpleNamespace(ohlcv=df, ticker=ticker, start=start, end=end)
        state["prepared"] = prepared
        return prepared

    def train(ticker: str, start: str, end: str, force_retrain: bool = False,
              episodes: int | None = None) -> Any:
        # Real TradingSDK.train returns a meta dict; mock keeps that shape.
        meta = {"ticker": ticker, "start": start, "end": end,
                "best_episode_return": 0.05}
        state["trained"] = meta
        return meta

    def backtest(ticker: str, start: str, end: str) -> Any:
        # Real BacktestResult exposes a nested ``metrics`` object.
        metrics = SimpleNamespace(
            total_return=0.123, sharpe=1.5, max_drawdown=-0.07, win_rate=0.55,
        )
        result = SimpleNamespace(metrics=metrics, q_max_min=0.0, q_max_max=1.0)
        state["backtested"] = result
        return result

    def predict_next(ticker: str, start: str, end: str) -> Any:
        # Real Prediction exposes ``future_prices`` (np.ndarray) +
        # ``future_actions`` (int ids); reasoning is a non-empty string.
        return SimpleNamespace(
            action="BUY",
            vscore=72.0,
            reasoning="RSI Oversold (24.7), MACD Bullish cross",
            future_prices=[10.0, 10.1, 10.2, 10.3, 10.4],
            future_actions=[0, 0, 2, 2, 1],  # BUY, BUY, HOLD, HOLD, SELL
        )

    sdk = SimpleNamespace(
        list_known_tickers=lambda: ("AAPL", "MSFT", "NVDA"),
        prepare_data=prepare_data,
        train=train,
        backtest=backtest,
        predict_next=predict_next,
        _state=state,
    )
    return sdk


@pytest.fixture
def golden_prediction() -> Any:
    """Provide a stub Prediction with all the fields the UI consumes."""
    return SimpleNamespace(
        action="SELL",
        vscore=88.5,
        reasoning="RSI Overbought (78.3), Volume spike +52%",
        future_prices=[100.0, 99.5, 99.0, 98.5, 98.0],
        future_actions=[1, 1, 1, 1, 1],  # all SELL
    )
