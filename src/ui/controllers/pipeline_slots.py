"""Finished-callback handlers for the four pipeline workers.

Splitting these out of :class:`AppController` keeps that class within the
150-LOC budget mandated by CLAUDE.md §3.1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.ui.controllers.app_state import AppState


class PipelineSlots:
    """Holds finished-callback logic and is composed by AppController."""

    def __init__(
        self,
        chart: Any,
        action_gauge: Any,
        reasoning_panel: Any,
        status_bar: Any,
        models_dir: Path,
        set_state: Callable[[AppState], None],
        store_prepared: Callable[[object], None],
    ) -> None:
        """Capture the widgets and state-mutating callables."""
        self.chart = chart
        self.action_gauge = action_gauge
        self.reasoning_panel = reasoning_panel
        self.status_bar = status_bar
        self.models_dir = models_dir
        self.set_state = set_state
        self.store_prepared = store_prepared

    def on_data_finished(self, payload: object) -> None:
        """DataWorker finished — populate chart and unlock Train."""
        if payload is None:
            self.set_state(AppState.IDLE)
            return
        self.store_prepared(payload)
        self.chart.set_data(getattr(payload, "ohlcv", None))
        self.set_state(AppState.DATA_READY)

    def on_train_finished(self, payload: object) -> None:
        """TrainWorker finished — unlock Backtest."""
        if payload is None:
            self.set_state(AppState.DATA_READY)
            return
        self.status_bar.refresh_models_count(self.models_dir)
        self.set_state(AppState.MODEL_READY)

    def on_backtest_finished(self, payload: object) -> None:
        """BacktestWorker finished — unlock Predict."""
        self.set_state(AppState.MODEL_READY if payload is None else AppState.BACKTEST_DONE)

    def on_predict_finished(self, payload: object) -> None:
        """PredictWorker finished — drive gauge / reasoning / overlay.

        Reads the canonical :class:`Prediction` fields ``action`` (str),
        ``vscore`` (0..100 float), ``reasoning`` (str), ``future_prices``
        (np.ndarray) and ``future_actions`` (np.ndarray of int action ids).
        Falls back to ``future_overlay`` for legacy mocks that haven't been
        updated.
        """
        if payload is None:
            self.set_state(AppState.BACKTEST_DONE)
            return
        self.action_gauge.set_action(str(getattr(payload, "action", "WAITING")))
        self.action_gauge.set_vscore(float(getattr(payload, "vscore", 0.0)))
        self.reasoning_panel.set_text(str(getattr(payload, "reasoning", "")))
        prices = getattr(payload, "future_prices", None)
        if prices is None:
            prices = getattr(payload, "future_overlay", None)
        actions = getattr(payload, "future_actions", None)
        if prices is not None:
            self.chart.set_future_overlay(prices, actions)
        self.set_state(AppState.BACKTEST_DONE)

    def on_reset_ui(self) -> None:
        """Clear chart/gauge/reasoning/overlay and return to IDLE."""
        self.chart.clear()
        self.action_gauge.reset()
        self.reasoning_panel.reset()
        self.store_prepared(None)
        self.set_state(AppState.IDLE)
