"""Unit tests for the :class:`ActionGauge` widget."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")


def test_action_gauge_default(qtbot) -> None:
    """At construction the gauge reads WAITING / 0%."""
    from src.ui.widgets.action_gauge import ActionGauge

    gauge = ActionGauge()
    qtbot.addWidget(gauge)
    assert gauge.action_text() == "WAITING"
    assert gauge.vscore_value() == 0


def test_action_gauge_set_action(qtbot) -> None:
    """``set_action`` updates label text and the QSS ``action`` property."""
    from src.ui.widgets.action_gauge import ActionGauge

    gauge = ActionGauge()
    qtbot.addWidget(gauge)
    for action in ("BUY", "SELL", "HOLD", "WAITING"):
        gauge.set_action(action)
        assert gauge.action_text() == action


def test_action_gauge_unknown_action_falls_back(qtbot) -> None:
    """An unknown action label falls back to WAITING (defensive)."""
    from src.ui.widgets.action_gauge import ActionGauge

    gauge = ActionGauge()
    qtbot.addWidget(gauge)
    gauge.set_action("STRADDLE")
    assert gauge.action_text() == "WAITING"


def test_action_gauge_vscore_clamp(qtbot) -> None:
    """Vscore values outside [0, 100] are clamped."""
    from src.ui.widgets.action_gauge import ActionGauge

    gauge = ActionGauge()
    qtbot.addWidget(gauge)
    gauge.set_vscore(150)
    assert gauge.vscore_value() == 100
    gauge.set_vscore(-10)
    assert gauge.vscore_value() == 0
    gauge.set_vscore(42.6)
    assert gauge.vscore_value() == 43


def test_action_gauge_reset(qtbot) -> None:
    """``reset`` returns the gauge to its default state."""
    from src.ui.widgets.action_gauge import ActionGauge

    gauge = ActionGauge()
    qtbot.addWidget(gauge)
    gauge.set_action("BUY")
    gauge.set_vscore(80)
    gauge.reset()
    assert gauge.action_text() == "WAITING"
    assert gauge.vscore_value() == 0
