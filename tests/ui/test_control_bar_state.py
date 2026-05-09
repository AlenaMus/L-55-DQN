"""Tests for the ControlBar state machine and validation."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")


def test_default_button_states(qtbot) -> None:
    """Prepare enabled, the other three disabled at construction."""
    from src.ui.widgets.control_bar import ControlBar

    bar = ControlBar(known_tickers=("AAPL",))
    qtbot.addWidget(bar)
    assert bar.prepare_button.isEnabled() is True
    assert bar.train_button.isEnabled() is False
    assert bar.backtest_button.isEnabled() is False
    assert bar.predict_button.isEnabled() is False


def test_effective_ticker_custom_wins(qtbot) -> None:
    """Custom field non-empty wins; empty falls back to dropdown."""
    from src.ui.widgets.control_bar import ControlBar

    bar = ControlBar(known_tickers=("AAPL", "MSFT"))
    qtbot.addWidget(bar)
    assert bar.effective_ticker() == "AAPL"
    bar.custom_ticker.setText("nvda")
    assert bar.effective_ticker() == "NVDA"
    bar.custom_ticker.setText("")
    assert bar.effective_ticker() == "AAPL"


def test_state_to_button_states_table() -> None:
    """The pure mapping covers every defined AppState."""
    from src.ui.controllers.app_state import AppState, state_to_button_states

    assert state_to_button_states(AppState.IDLE) == {"prepare": True, "train": False, "backtest": False, "predict": False}
    assert state_to_button_states(AppState.DATA_READY)["train"] is True
    assert state_to_button_states(AppState.MODEL_READY)["backtest"] is True
    assert state_to_button_states(AppState.BACKTEST_DONE)["predict"] is True
    assert state_to_button_states(AppState.TRAINING) == {"prepare": False, "train": False, "backtest": False, "predict": False}
    invalid = state_to_button_states(AppState.IDLE, ticker_valid=False)
    assert all(v is False for v in invalid.values())


def test_inline_validation_borders(qtbot) -> None:
    """An empty ticker marks the line edit invalid; typing clears it."""
    from src.ui.widgets.control_bar import ControlBar

    bar = ControlBar(known_tickers=("",))
    qtbot.addWidget(bar)
    bar.custom_ticker.setText("")
    bar._refresh_validity()
    assert bool(bar.custom_ticker.property("invalid")) is True
    bar.custom_ticker.setText("AMD")
    assert bool(bar.custom_ticker.property("invalid")) is False
