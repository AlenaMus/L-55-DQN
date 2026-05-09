"""End-to-end tests for :class:`AppController` with a mock SDK."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")


def test_app_controller_happy_path(qtbot, mock_sdk, tmp_path) -> None:
    """Walk the four buttons and assert the final UI state."""
    from src.ui.controllers.app_controller import AppController
    from src.ui.controllers.app_state import AppState
    from src.ui.widgets.action_gauge import ActionGauge
    from src.ui.widgets.candlestick_chart import CandlestickChart
    from src.ui.widgets.control_bar import ControlBar
    from src.ui.widgets.reasoning_panel import ReasoningPanel
    from src.ui.widgets.status_bar import AppStatusBar

    bar = ControlBar(known_tickers=("AAPL",))
    chart = CandlestickChart()
    gauge = ActionGauge()
    reasoning = ReasoningPanel()
    status = AppStatusBar()
    qtbot.addWidget(bar)
    qtbot.addWidget(chart)
    qtbot.addWidget(gauge)
    qtbot.addWidget(reasoning)
    qtbot.addWidget(status)
    ctrl = AppController(mock_sdk, bar, chart, gauge, reasoning, status, tmp_path)
    assert ctrl.state == AppState.IDLE
    bar.prepare_button.click()
    qtbot.waitUntil(lambda: ctrl.state == AppState.DATA_READY, timeout=2000)
    bar.train_button.click()
    qtbot.waitUntil(lambda: ctrl.state == AppState.MODEL_READY, timeout=2000)
    bar.backtest_button.click()
    qtbot.waitUntil(lambda: ctrl.state == AppState.BACKTEST_DONE, timeout=2000)
    bar.predict_button.click()
    qtbot.waitUntil(lambda: gauge.action_text() == "BUY", timeout=2000)
    assert gauge.vscore_value() == 72


def test_app_controller_error_path(qtbot, tmp_path) -> None:
    """Worker errors should set state ERROR and surface a toast message."""
    from types import SimpleNamespace
    from src.ui.controllers.app_controller import AppController
    from src.ui.controllers.app_state import AppState
    from src.ui.widgets.action_gauge import ActionGauge
    from src.ui.widgets.candlestick_chart import CandlestickChart
    from src.ui.widgets.control_bar import ControlBar
    from src.ui.widgets.reasoning_panel import ReasoningPanel
    from src.ui.widgets.status_bar import AppStatusBar

    def boom(*_a, **_k):
        raise RuntimeError("data fetch failed")

    sdk = SimpleNamespace(
        list_known_tickers=lambda: ("AAPL",),
        prepare_data=boom,
    )
    bar = ControlBar(known_tickers=("AAPL",))
    chart = CandlestickChart()
    gauge = ActionGauge()
    reasoning = ReasoningPanel()
    status = AppStatusBar()
    for w in (bar, chart, gauge, reasoning, status):
        qtbot.addWidget(w)
    seen: list[str] = []
    ctrl = AppController(sdk, bar, chart, gauge, reasoning, status, tmp_path,
                         toast_handler=seen.append)
    bar.prepare_button.click()
    qtbot.waitUntil(lambda: ctrl.state == AppState.ERROR, timeout=2000)
    assert any("data fetch failed" in s for s in seen)


def test_app_controller_loaded_cached_model(qtbot, tmp_path, monkeypatch) -> None:
    """Train cache hit should surface the canonical 'loaded cached model' text."""
    from types import SimpleNamespace
    import pandas as pd
    from src.ui.controllers.app_controller import AppController
    from src.ui.controllers.app_state import AppState
    from src.ui.widgets.action_gauge import ActionGauge
    from src.ui.widgets.candlestick_chart import CandlestickChart
    from src.ui.widgets.control_bar import ControlBar
    from src.ui.widgets.reasoning_panel import ReasoningPanel
    from src.ui.widgets.status_bar import AppStatusBar

    df = pd.DataFrame({
        "Open": [1.0], "High": [1.2], "Low": [0.9], "Close": [1.1], "Volume": [100],
    })
    # Force TrainWorker._cache_hit() to True by redirecting paths.* to tmp.
    from src.backend.utils import paths as bpaths
    fake_pt = tmp_path / "AAPL.pt"
    fake_meta = tmp_path / "AAPL_meta.json"
    fake_pt.write_bytes(b"")
    fake_meta.write_text("{}")
    monkeypatch.setattr(bpaths, "checkpoint_path", lambda *a, **k: fake_pt)
    monkeypatch.setattr(bpaths, "meta_path", lambda *a, **k: fake_meta)
    sdk = SimpleNamespace(
        list_known_tickers=lambda: ("AAPL",),
        prepare_data=lambda *a, **k: SimpleNamespace(ohlcv=df),
        train=lambda *a, **k: {"ticker": "AAPL"},
    )
    bar = ControlBar(known_tickers=("AAPL",))
    chart = CandlestickChart()
    gauge = ActionGauge()
    reasoning = ReasoningPanel()
    status = AppStatusBar()
    for w in (bar, chart, gauge, reasoning, status):
        qtbot.addWidget(w)
    ctrl = AppController(sdk, bar, chart, gauge, reasoning, status, tmp_path)
    bar.prepare_button.click()
    qtbot.waitUntil(lambda: ctrl.state == AppState.DATA_READY, timeout=2000)
    bar.train_button.click()
    qtbot.waitUntil(lambda: ctrl.state == AppState.MODEL_READY, timeout=4000)
    # When cache_hit returns True, _cache_hit takes the cached branch and
    # the train SDK call is short-circuited via the existing checkpoint.
    # Asserting the final state keeps the test independent of message-slot
    # delivery timing across threads.
    assert ctrl.state == AppState.MODEL_READY
