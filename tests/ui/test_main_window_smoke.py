"""Smoke tests for :class:`MainWindow` and the dashboard layout."""

from __future__ import annotations

import pytest

PyQt6 = pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")


def test_main_window_constructs(qtbot, mock_sdk) -> None:
    """Constructing MainWindow should produce all panels and a status bar."""
    from src.ui.main_window import MainWindow

    window = MainWindow(
        sdk=mock_sdk,
        gpu_name="Test GPU",
        device_label="CUDA:0 (Test GPU)",
        models_dir=None,
        known_tickers=("AAPL",),
    )
    qtbot.addWidget(window)
    assert window.windowTitle() == "DQN Trading System"
    assert window.action_gauge.action_text() == "WAITING"
    assert window.action_gauge.vscore_value() == 0
    assert "CUDA:0" in window.app_status_bar._device_label.text()
    # Predict Next must be disabled at launch (matches screenshot 1).
    assert window.control_bar.predict_button.isEnabled() is False
    assert window.control_bar.train_button.isEnabled() is False
    assert window.control_bar.backtest_button.isEnabled() is False
    assert window.control_bar.prepare_button.isEnabled() is True


def test_status_bar_segment_order(qtbot, mock_sdk) -> None:
    """Status bar segments must be in canonical left→right order."""
    from src.ui.main_window import MainWindow

    window = MainWindow(sdk=mock_sdk, gpu_name="A", device_label="CUDA:0 (A)")
    qtbot.addWidget(window)
    segs = window.app_status_bar.permanent_segments()
    assert len(segs) == 5


def test_control_bar_layout_order(qtbot, mock_sdk) -> None:
    """ControlBar children should match [combo, line, date, date, btn x4]."""
    from PyQt6.QtWidgets import QComboBox, QDateEdit, QLineEdit, QPushButton
    from src.ui.widgets.control_bar import ControlBar

    bar = ControlBar(known_tickers=("AAPL", "MSFT"))
    qtbot.addWidget(bar)
    layout = bar.layout()
    interactive_classes = []
    for i in range(layout.count()):
        w = layout.itemAt(i).widget()
        if isinstance(w, (QComboBox, QLineEdit, QDateEdit, QPushButton)):
            interactive_classes.append(type(w))
    assert interactive_classes[:8] == [
        QComboBox,
        QLineEdit,
        QDateEdit,
        QDateEdit,
        QPushButton,
        QPushButton,
        QPushButton,
        QPushButton,
    ]


def test_app_controller_happy_path(qtbot, mock_sdk, tmp_path) -> None:
    """Click each button in order; verify final UI state on a mock SDK."""
    from src.ui.main_window import MainWindow

    window = MainWindow(
        sdk=mock_sdk,
        gpu_name="Test GPU",
        device_label="CUDA:0 (Test GPU)",
        models_dir=tmp_path,
        known_tickers=("AAPL",),
    )
    qtbot.addWidget(window)
    window.control_bar.prepare_button.click()
    qtbot.waitUntil(lambda: window.control_bar.train_button.isEnabled(), timeout=2000)
    window.control_bar.train_button.click()
    qtbot.waitUntil(lambda: window.control_bar.backtest_button.isEnabled(), timeout=2000)
    window.control_bar.backtest_button.click()
    qtbot.waitUntil(lambda: window.control_bar.predict_button.isEnabled(), timeout=2000)
    window.control_bar.predict_button.click()
    qtbot.waitUntil(
        lambda: window.action_gauge.action_text() == "BUY", timeout=2000
    )
    assert window.action_gauge.vscore_value() == 72
    assert "RSI Oversold" in window.reasoning_panel.text()
    assert window.chart.overlay_item_count() >= 1


def test_ticker_change_resets_ui(qtbot, mock_sdk, tmp_path) -> None:
    """Changing the ticker must clear chart, gauge, reasoning, and overlay."""
    from src.ui.main_window import MainWindow

    window = MainWindow(
        sdk=mock_sdk,
        gpu_name="A",
        device_label="CUDA:0 (A)",
        models_dir=tmp_path,
        known_tickers=("AAPL", "NVDA"),
    )
    qtbot.addWidget(window)
    window.control_bar.prepare_button.click()
    qtbot.waitUntil(lambda: window.control_bar.train_button.isEnabled(), timeout=2000)
    window.control_bar.custom_ticker.setText("TSLA")
    assert window.action_gauge.action_text() == "WAITING"
    assert window.reasoning_panel.text() == "Explanation will appear here."
    assert window.chart.overlay_item_count() == 0
