"""State machine that drives the four-button enable rules.

Single source of truth for the sequential pipeline:
``IDLE → DATA_LOADING → DATA_READY → TRAINING → MODEL_READY →
BACKTESTING → BACKTEST_DONE → PREDICTING``. Errors transition to ``ERROR``
which behaves like ``IDLE`` for the next user input.
"""

from __future__ import annotations

from enum import Enum, auto

from src.ui.widgets.control_bar import ButtonStates


class AppState(Enum):
    """High-level state of the trading-pipeline UI."""

    IDLE = auto()
    DATA_LOADING = auto()
    DATA_READY = auto()
    TRAINING = auto()
    MODEL_READY = auto()
    BACKTESTING = auto()
    BACKTEST_DONE = auto()
    PREDICTING = auto()
    ERROR = auto()


def state_to_button_states(state: AppState, *, ticker_valid: bool = True) -> ButtonStates:
    """Map an :class:`AppState` to the four-button enable flags.

    Args:
        state: Current pipeline state.
        ticker_valid: Whether the control bar currently reports a valid ticker.

    Returns:
        :class:`ButtonStates` with the prepare/train/backtest/predict flags.
    """
    if not ticker_valid:
        return {"prepare": False, "train": False, "backtest": False, "predict": False}
    if state in (AppState.DATA_LOADING, AppState.TRAINING, AppState.BACKTESTING, AppState.PREDICTING):
        return {"prepare": False, "train": False, "backtest": False, "predict": False}
    if state in (AppState.IDLE, AppState.ERROR):
        return {"prepare": True, "train": False, "backtest": False, "predict": False}
    if state == AppState.DATA_READY:
        return {"prepare": True, "train": True, "backtest": False, "predict": False}
    if state == AppState.MODEL_READY:
        return {"prepare": True, "train": True, "backtest": True, "predict": False}
    if state == AppState.BACKTEST_DONE:
        return {"prepare": True, "train": True, "backtest": True, "predict": True}
    return {"prepare": True, "train": False, "backtest": False, "predict": False}


def state_to_backend_label(state: AppState) -> str:
    """Map a state to the human-readable label shown in the status bar."""
    return {
        AppState.IDLE: "Ready",
        AppState.DATA_LOADING: "Fetching data…",
        AppState.DATA_READY: "Ready",
        AppState.TRAINING: "Training…",
        AppState.MODEL_READY: "Ready",
        AppState.BACKTESTING: "Backtesting…",
        AppState.BACKTEST_DONE: "Ready",
        AppState.PREDICTING: "Predicting…",
        AppState.ERROR: "Error",
    }[state]
