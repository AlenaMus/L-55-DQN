"""Entry point for the DQN Trading System dashboard.

Performs the CUDA + pynvml self-checks mandated by PRD 3 §2.11 / CLAUDE
§6.1 before constructing :class:`MainWindow`. On a CPU-only machine a
fatal-error dialog is shown and the process exits with code 1.

Run with::

    python -m src.ui.app
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, QThread
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication, QMessageBox

INSTALL_HINT = (
    "PyTorch with CUDA 12.8 is required (Blackwell sm_120).\n"
    "Install with:\n"
    "    pip install --pre torch --index-url "
    "https://download.pytorch.org/whl/nightly/cu128"
)


def _project_root() -> Path:
    """Return the project root (``L-55-DQN/``)."""
    return Path(__file__).resolve().parents[2]


def _load_setup() -> dict:
    """Load ``config/setup.json`` from the project root."""
    cfg = _project_root() / "config" / "setup.json"
    return json.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {}


def _apply_theme(app: QApplication) -> None:
    """Read the QSS and apply it globally."""
    qss_path = Path(__file__).parent / "styles" / "dark_theme.qss"
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))


def _fatal_dialog(title: str, body: str) -> None:
    """Show a modal fatal-error dialog with the install hint."""
    box = QMessageBox()
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle(title)
    box.setText(body)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.exec()


def _check_cuda() -> tuple[bool, str]:
    """Return ``(ok, message)`` from the torch.cuda + pynvml self-check."""
    try:
        import torch
    except ImportError as exc:
        return False, f"PyTorch not installed: {exc}\n\n{INSTALL_HINT}"
    if not torch.cuda.is_available():
        return False, f"torch.cuda.is_available() == False.\n\n{INSTALL_HINT}"
    try:
        import pynvml
        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() < 1:
            return False, "pynvml reports no NVIDIA devices."
    except Exception as exc:  # noqa: BLE001
        return False, f"pynvml failed: {exc}"
    return True, ""


def _resolve_sdk() -> object:
    """Instantiate :class:`TradingSDK` if available, else a permissive stub."""
    try:  # pragma: no cover - exercised only on the GPU box
        from src.backend.sdk.trading_sdk import TradingSDK  # type: ignore

        return TradingSDK()
    except Exception:  # noqa: BLE001
        from types import SimpleNamespace

        cfg = _load_setup()
        tickers = tuple(cfg.get("data", {}).get("known_tickers", ()))
        return SimpleNamespace(
            list_known_tickers=lambda: tickers,
            prepare_data=lambda *a, **k: SimpleNamespace(ohlcv=None),
            train=lambda *a, **k: SimpleNamespace(from_cache=False),
            backtest=lambda *a, **k: SimpleNamespace(total_return=0.0),
            predict_next=lambda *a, **k: SimpleNamespace(
                action="HOLD", vscore=0.0, reasoning="No clear signal.",
                future_overlay=None,
            ),
        )


def _build_telemetry(parent_app: QApplication) -> tuple[object, str, str]:
    """Build the GPU monitor + telemetry worker. Returns (worker, name, label)."""
    from src.backend.telemetry.gpu_monitor import GpuMonitor
    from src.backend.telemetry.system_monitor import SystemMonitor
    from src.ui.workers.telemetry_worker import TelemetryWorker

    gpu = GpuMonitor(0)
    sysm = SystemMonitor()
    try:
        import torch as torch_mod
    except Exception:  # pragma: no cover
        torch_mod = None
    worker = TelemetryWorker(sysm, gpu, torch_mod, interval_ms=1000)
    return worker, gpu.name, f"CUDA:0 ({gpu.name})"


def _install_excepthook() -> None:
    """Route any uncaught exception to ``logs/dqn-trader.log`` with traceback."""
    from src.backend.utils.logger import get_logger
    log = get_logger("dqn.ui.app")

    def hook(exc_type, exc, tb):  # type: ignore[no-untyped-def]
        log.error("UNCAUGHT %s: %s", exc_type.__name__, exc, exc_info=(exc_type, exc, tb))
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = hook


def main(argv: Optional[list[str]] = None) -> int:
    """Application entry point.

    Args:
        argv: Optional argv list (defaults to ``sys.argv``).

    Returns:
        Process exit code: 0 on clean exit, 1 on CUDA/pynvml failure.
    """
    _install_excepthook()
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(argv if argv is not None else sys.argv)
    _apply_theme(app)

    ok, msg = _check_cuda()
    if not ok:
        _fatal_dialog("CUDA self-check failed", msg)
        return 1

    cfg = _load_setup()
    tickers = tuple(cfg.get("data", {}).get("known_tickers", ()))
    sdk = _resolve_sdk()
    telemetry_worker, gpu_name, device_label = _build_telemetry(app)

    from src.ui.main_window import MainWindow

    window = MainWindow(
        sdk=sdk,
        gpu_name=gpu_name,
        device_label=device_label,
        models_dir=_project_root() / "models",
        known_tickers=tickers,
    )
    tele_thread = QThread()
    telemetry_worker.moveToThread(tele_thread)
    tele_thread.started.connect(telemetry_worker.start)
    window.attach_telemetry(telemetry_worker)
    tele_thread.start()
    window.show()
    code = app.exec()
    telemetry_worker.stop()
    tele_thread.quit()
    tele_thread.wait(1000)
    return int(code)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
