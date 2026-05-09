"""pytest-qt tests for the worker QObjects."""

from __future__ import annotations

import re
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")


def test_data_worker_emits_finished(qtbot, mock_sdk) -> None:
    """DataWorker.finished should fire with the SDK payload."""
    from src.ui.workers.data_worker import DataWorker

    worker = DataWorker(mock_sdk, "AAPL", "2020-01-01", "2020-02-01")
    with qtbot.waitSignal(worker.finished, timeout=2000) as blocker:
        worker.run()
    payload = blocker.args[0]
    assert payload is not None
    assert payload.ticker == "AAPL"


def test_data_worker_emits_error(qtbot) -> None:
    """A SDK exception should surface on the ``error`` signal, not crash."""
    from src.ui.workers.data_worker import DataWorker

    sdk = SimpleNamespace(prepare_data=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    worker = DataWorker(sdk, "AAPL", "2020-01-01", "2020-02-01")
    with qtbot.waitSignal(worker.error, timeout=2000) as blocker:
        worker.run()
    assert "boom" in blocker.args[0]


def test_train_worker_emits_training_messages(qtbot, mock_sdk) -> None:
    """TrainWorker should emit at least 'Training X…' and 'Training complete.'."""
    from src.ui.workers.train_worker import TrainWorker

    worker = TrainWorker(mock_sdk, "AAPL", "2020-01-01", "2020-02-01")
    messages: list[str] = []
    worker.message.connect(messages.append)
    with qtbot.waitSignal(worker.finished, timeout=3000):
        worker.run()
    assert any("Training AAPL" in m for m in messages), messages
    assert any("Training complete" in m or "loaded cached model" in m for m in messages), messages


def test_train_worker_cancel_after_run(qtbot) -> None:
    """Pre-flight cancel + run should finish cleanly within 2 s and emit None."""
    from src.ui.workers.train_worker import TrainWorker

    sdk = SimpleNamespace(
        train=lambda *a, **k: (time.sleep(0.05), {"ticker": a[0]})[1]
    )
    worker = TrainWorker(sdk, "AAPL", "s", "e")
    worker.cancel()  # request cancel before run
    start = time.time()
    payload_box: list[object] = []
    worker.finished.connect(payload_box.append)
    with qtbot.waitSignal(worker.finished, timeout=2000):
        worker.run()
    assert time.time() - start < 2.0
    assert payload_box[0] is None  # cancelled path emits None


def test_predict_worker_emits_prediction(qtbot, mock_sdk) -> None:
    """PredictWorker.finished must carry a Prediction-like payload."""
    from src.ui.workers.predict_worker import PredictWorker

    worker = PredictWorker(mock_sdk, "AAPL", "2020-01-01", "2020-02-01")
    with qtbot.waitSignal(worker.finished, timeout=2000) as blocker:
        worker.run()
    pred = blocker.args[0]
    assert pred.action == "BUY"
    assert 0 <= pred.vscore <= 100


def test_telemetry_worker_tick_once() -> None:
    """TelemetryWorker.tick_once should produce a fully populated sample."""
    from src.ui.workers.telemetry_worker import TelemetryWorker

    sysm = SimpleNamespace(sample=lambda: SimpleNamespace(memory_mb=512.0, cpu_pct=12.3))
    gpu = SimpleNamespace(
        name="Mock GPU",
        sample=lambda torch: SimpleNamespace(
            name="Mock GPU",
            util_pct=42.0,
            vram_used_mib=1024.0,
            vram_total_mib=16000.0,
            process_peak_mib=200.0,
        ),
    )
    worker = TelemetryWorker(sysm, gpu, torch_module=None, interval_ms=1000)
    sample = worker.tick_once()
    assert sample.gpu_name == "Mock GPU"
    assert sample.gpu_pct == 42.0
    assert sample.vram_total == 16000.0
