"""Top-level QMainWindow assembling the dashboard.

Layout (matching screenshot 1)::

    +------------------------------------------------------------+
    | ControlBar                                                 |
    +-------------------------------+----------------------------+
    |                               | ActionGauge                |
    |                               +----------------------------+
    | CandlestickChart              | TelemetryPanel             |
    |                               +----------------------------+
    |                               | ReasoningPanel             |
    +-------------------------------+----------------------------+
    | AppStatusBar                                               |
    +------------------------------------------------------------+
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PyQt6.QtWidgets import QMainWindow, QSplitter, QVBoxLayout, QWidget

from src.ui.controllers.app_controller import AppController
from src.ui.widgets.action_gauge import ActionGauge
from src.ui.widgets.candlestick_chart import CandlestickChart
from src.ui.widgets.control_bar import ControlBar
from src.ui.widgets.reasoning_panel import ReasoningPanel
from src.ui.widgets.status_bar import AppStatusBar
from src.ui.widgets.telemetry_panel import TelemetryPanel
from src.ui.widgets.toast import ToastLabel


class MainWindow(QMainWindow):
    """The dashboard. See module docstring for layout."""

    def __init__(
        self,
        sdk: object,
        gpu_name: str = "unknown",
        device_label: str = "CUDA:0 (unknown)",
        models_dir: Optional[Path] = None,
        known_tickers: Iterable[str] = (),
        parent: Optional[QWidget] = None,
    ) -> None:
        """Construct widgets, splitters, and the AppController.

        Args:
            sdk: Backend ``TradingSDK``-like object.
            gpu_name: Cached pynvml device name.
            device_label: Status-bar device segment text (``"CUDA:0 (...)"``).
            models_dir: Directory holding ``.pt`` checkpoints.
            known_tickers: Initial dropdown contents.
            parent: Optional Qt parent.
        """
        super().__init__(parent)
        self.setWindowTitle("DQN Trading System")
        self.resize(1500, 850)

        self.control_bar = ControlBar(known_tickers=known_tickers)
        self.chart = CandlestickChart()
        self.action_gauge = ActionGauge()
        self.telemetry_panel = TelemetryPanel(gpu_name=gpu_name)
        self.reasoning_panel = ReasoningPanel()
        self.app_status_bar = AppStatusBar()
        self.app_status_bar.set_device(device_label)
        self.setStatusBar(self.app_status_bar)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(6)
        right_layout.addWidget(self.action_gauge)
        right_layout.addWidget(self.telemetry_panel)
        right_layout.addWidget(self.reasoning_panel, stretch=1)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.chart)
        self.splitter.addWidget(right_panel)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)

        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(4, 4, 4, 4)
        central_layout.setSpacing(4)
        central_layout.addWidget(self.control_bar)
        central_layout.addWidget(self.splitter, stretch=1)
        self.setCentralWidget(central)

        self.toast = ToastLabel(self)
        models_path = models_dir or Path("models")
        self.controller = AppController(
            sdk=sdk,
            control_bar=self.control_bar,
            chart=self.chart,
            action_gauge=self.action_gauge,
            reasoning_panel=self.reasoning_panel,
            status_bar=self.app_status_bar,
            models_dir=models_path,
            toast_handler=self.toast.show_message,
            parent=self,
        )
        self.app_status_bar.refresh_models_count(models_path)

        quit_shortcut = QShortcut(QKeySequence.StandardKey.Quit, self)
        quit_shortcut.activated.connect(self.close)

    def attach_telemetry(self, telemetry_worker: object) -> None:
        """Wire a :class:`TelemetryWorker` to the telemetry panel.

        Args:
            telemetry_worker: Worker emitting ``sample(TelemetrySample)``.
        """
        getattr(telemetry_worker, "sample").connect(
            self._on_telemetry_sample, type=Qt.ConnectionType.QueuedConnection
        )

    def _on_telemetry_sample(self, sample: object) -> None:
        """Forward a telemetry sample into the panel."""
        self.telemetry_panel.update_sample(
            memory_mb=float(getattr(sample, "memory_mb", 0.0)),
            cpu_pct=float(getattr(sample, "cpu_pct", 0.0)),
            gpu_pct=float(getattr(sample, "gpu_pct", 0.0)),
            vram_used=float(getattr(sample, "vram_used", 0.0)),
            vram_total=float(getattr(sample, "vram_total", 0.0)),
        )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: D401, N802
        """Cancel any active worker before closing."""
        try:
            self.controller.shutdown(timeout_ms=2000)
        finally:
            super().closeEvent(event)
