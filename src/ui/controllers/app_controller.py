"""Owns the SDK and the four sequential workers.

Routes ControlBar clicks to QThread workers and worker signals to widget
slots via ``Qt.QueuedConnection``. Worker plumbing lives in
``worker_runner``; finished-callback widget mutation lives in
``pipeline_slots``. This class only holds wiring + the state machine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from PyQt6.QtCore import QObject, pyqtSlot

from src.ui.controllers.app_state import AppState, state_to_backend_label, state_to_button_states
from src.ui.controllers.pipeline_slots import PipelineSlots
from src.ui.controllers.worker_runner import ActiveJob, launch, stop
from src.ui.widgets.control_bar import ControlBar
from src.ui.workers.backtest_worker import BacktestWorker
from src.ui.workers.data_worker import DataWorker
from src.ui.workers.predict_worker import PredictWorker
from src.ui.workers.train_worker import TrainWorker


class AppController(QObject):
    """Glue object connecting widgets, workers, and the state machine."""

    def __init__(
        self,
        sdk: Any,
        control_bar: ControlBar,
        chart: Any,
        action_gauge: Any,
        reasoning_panel: Any,
        status_bar: Any,
        models_dir: Path,
        toast_handler: Optional[Any] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        """Wire SDK + widgets and seed the IDLE state."""
        super().__init__(parent)
        self.sdk, self.control_bar, self.status_bar = sdk, control_bar, status_bar
        self.toast_handler = toast_handler
        self._state = AppState.IDLE
        self._prepared: object = None
        self._job: Optional[ActiveJob] = None
        self._slots = PipelineSlots(
            chart=chart,
            action_gauge=action_gauge,
            reasoning_panel=reasoning_panel,
            status_bar=status_bar,
            models_dir=models_dir,
            set_state=self._set_state,
            store_prepared=self._store_prepared,
        )
        try:
            if hasattr(sdk, "list_known_tickers"):
                t = tuple(sdk.list_known_tickers())
                if t:
                    control_bar.set_known_tickers(t)
        except Exception:  # noqa: BLE001
            pass
        control_bar.prepare_clicked.connect(self.on_prepare)
        control_bar.train_clicked.connect(self.on_train)
        control_bar.backtest_clicked.connect(self.on_backtest)
        control_bar.predict_clicked.connect(self.on_predict)
        control_bar.ticker_changed.connect(self._reset_pipeline)
        control_bar.date_changed.connect(self._reset_pipeline)
        status_bar.set_cancel_handler(self.cancel_active)
        self._apply_state()

    @property
    def state(self) -> AppState:
        """Current :class:`AppState`."""
        return self._state

    def _store_prepared(self, payload: object) -> None:
        """Store the prepared-data payload for later workers."""
        self._prepared = payload

    def _set_state(self, new_state: AppState) -> None:
        """Set state and refresh UI. The active job is intentionally NOT
        cleared here — dropping the QThread Python ref while it's still
        spinning down deadlocks PyQt's SIP cleanup. Replaced on next launch.
        """
        self._state = new_state
        self._apply_state()

    def _apply_state(self) -> None:
        """Push the current state into the UI widgets."""
        s = self._state
        self.control_bar.set_button_states(
            state_to_button_states(s, ticker_valid=self.control_bar.is_valid())
        )
        self.status_bar.set_backend_state(state_to_backend_label(s))
        busy = s in (AppState.DATA_LOADING, AppState.TRAINING, AppState.BACKTESTING, AppState.PREDICTING)
        self.status_bar.set_busy(busy, allow_cancel=s == AppState.TRAINING)

    def _inputs(self) -> tuple[str, str, str]:
        """Return ``(ticker, start, end)`` from the control bar."""
        s, e = self.control_bar.date_range()
        return self.control_bar.effective_ticker(), s, e

    @pyqtSlot()
    def on_prepare(self) -> None:
        """Prepare Data click → start a :class:`DataWorker`."""
        if not self.control_bar.is_valid():
            return
        t, s, e = self._inputs()
        self._set_state(AppState.DATA_LOADING)
        self._launch(DataWorker(self.sdk, t, s, e), self._on_data_finished)

    @pyqtSlot()
    def on_train(self) -> None:
        """Train Model click → start a :class:`TrainWorker`."""
        t, s, e = self._inputs()
        self._set_state(AppState.TRAINING)
        self._launch(TrainWorker(self.sdk, t, s, e, self._prepared), self._on_train_finished)

    @pyqtSlot()
    def on_backtest(self) -> None:
        """Run Backtest click → start a :class:`BacktestWorker`."""
        t, s, e = self._inputs()
        self._set_state(AppState.BACKTESTING)
        self._launch(BacktestWorker(self.sdk, t, s, e, self._prepared), self._on_backtest_finished)

    @pyqtSlot()
    def on_predict(self) -> None:
        """Predict Next click → start a :class:`PredictWorker`."""
        t, s, e = self._inputs()
        self._set_state(AppState.PREDICTING)
        self._launch(PredictWorker(self.sdk, t, s, e), self._on_predict_finished)

    # @pyqtSlot wrappers ensure cross-thread QueuedConnection delivery —
    # PipelineSlots is a plain Python class so connecting its methods
    # directly with QueuedConnection silently never fires.
    @pyqtSlot(object)
    def _on_data_finished(self, p: object) -> None: self._slots.on_data_finished(p)
    @pyqtSlot(object)
    def _on_train_finished(self, p: object) -> None: self._slots.on_train_finished(p)
    @pyqtSlot(object)
    def _on_backtest_finished(self, p: object) -> None: self._slots.on_backtest_finished(p)
    @pyqtSlot(object)
    def _on_predict_finished(self, p: object) -> None: self._slots.on_predict_finished(p)

    def cancel_active(self) -> None:
        """Cancel the currently active worker, if any."""
        if self._job and self._job.worker:
            self._job.worker.cancel()

    def shutdown(self, timeout_ms: int = 2000) -> None:
        """Cancel + join any active worker thread."""
        if self._job is not None:
            stop(self._job, timeout_ms)
            self._job = None

    def _launch(self, worker: Any, finished_slot: Any) -> None:
        """Hand off a worker to :func:`worker_runner.launch`."""
        self._job = launch(worker, message_slot=self.status_bar.set_progress_message,
                           error_slot=self._on_worker_error, finished_slot=finished_slot)

    @pyqtSlot(str)
    def _on_worker_error(self, msg: str) -> None:
        """Surface a worker error in the toast and status bar."""
        if self.toast_handler is not None:
            self.toast_handler(msg)
        self.status_bar.set_progress_message(f"Error: {msg}")
        self._set_state(AppState.ERROR)

    def _reset_pipeline(self, *_args: Any) -> None:
        """Reset UI + drop SDK in-memory caches on ticker/date change."""
        self._slots.on_reset_ui()
        clear = getattr(self.sdk, "clear_in_memory_caches", None)
        if callable(clear):
            try: clear()
            except Exception: pass  # noqa: BLE001, E701
