"""Background worker that calls ``sdk.predict_next``."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import pyqtSignal

from src.ui.workers.base_worker import BaseWorker


class PredictWorker(BaseWorker):
    """Run :meth:`TradingSDK.predict_next` off the UI thread."""

    finished = pyqtSignal(object)

    def __init__(self, sdk: Any, ticker: str, start: str, end: str) -> None:
        """Capture SDK and parameters for the upcoming prediction.

        Args:
            sdk: The TradingSDK instance.
            ticker: Symbol to predict on.
            start: ISO start date used to locate the matching checkpoint.
            end: ISO end date used to locate the matching checkpoint.
        """
        super().__init__()
        self._sdk = sdk
        self._ticker = ticker
        self._start = start
        self._end = end

    def run(self) -> None:
        """Invoke predict_next and emit finished/error."""
        self.started.emit()
        self.message.emit(f"Predicting {self._ticker}…")
        try:
            payload = self._sdk.predict_next(self._ticker, self._start, self._end)
            action = getattr(payload, "action", "?")
            vscore = getattr(payload, "vscore", 0.0)
            self.message.emit(f"Prediction: {action} ({vscore:.0f}%)")
            self.finished.emit(payload)
        except Exception as exc:  # noqa: BLE001
            self.emit_error(exc, where="predict_next")
