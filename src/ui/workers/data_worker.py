"""Background worker that calls ``sdk.prepare_data``."""

from __future__ import annotations

from typing import Any, Optional

from PyQt6.QtCore import pyqtSignal

from src.ui.workers.base_worker import BaseWorker


class DataWorker(BaseWorker):
    """Run :meth:`TradingSDK.prepare_data` off the UI thread."""

    finished = pyqtSignal(object)

    def __init__(self, sdk: Any, ticker: str, start: str, end: str) -> None:
        """Capture SDK and parameters for the upcoming run.

        Args:
            sdk: The TradingSDK instance.
            ticker: Symbol to fetch.
            start: ISO start date.
            end: ISO end date.
        """
        super().__init__()
        self._sdk = sdk
        self._ticker = ticker
        self._start = start
        self._end = end

    def run(self) -> None:
        """Fetch data, emit progress, then finished/error."""
        self.started.emit()
        self.message.emit(f"Fetching {self._ticker}…")
        try:
            if self.is_cancelled():
                self.message.emit("Cancelled.")
                self.finished.emit(None)
                return
            payload = self._sdk.prepare_data(self._ticker, self._start, self._end)
            self.progress.emit(100)
            self.message.emit(f"Data ready: {self._ticker}")
            self.finished.emit(payload)
        except Exception as exc:  # noqa: BLE001
            self.emit_error(exc, where="prepare_data")
