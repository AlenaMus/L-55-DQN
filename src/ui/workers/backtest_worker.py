"""Background worker that calls ``sdk.backtest``.

The real :class:`TradingSDK` exposes ``backtest(ticker, start, end)``;
no progress callback is supported (the backtest is fast on the test
split). After completion the message segment shows the total return.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import pyqtSignal

from src.ui.workers.base_worker import BaseWorker


class BacktestWorker(BaseWorker):
    """Run :meth:`TradingSDK.backtest` off the UI thread."""

    finished = pyqtSignal(object)

    def __init__(
        self,
        sdk: Any,
        ticker: str,
        start: str,
        end: str,
        prepared: object | None = None,
    ) -> None:
        """Capture SDK and parameters for the upcoming backtest run.

        Args:
            sdk: The TradingSDK instance.
            ticker: Symbol being tested.
            start: ISO start date.
            end: ISO end date.
            prepared: Unused; retained for AppController compatibility.
        """
        super().__init__()
        self._sdk = sdk
        self._ticker = ticker
        self._start = start
        self._end = end
        self._prepared = prepared

    def run(self) -> None:
        """Run backtest, emit message + finished/error."""
        self.started.emit()
        self.message.emit(f"Backtesting {self._ticker}…")
        try:
            payload = self._sdk.backtest(self._ticker, self._start, self._end)
            self.message.emit(self._summary(payload))
            self.finished.emit(payload)
        except Exception as exc:  # noqa: BLE001
            self.emit_error(exc, where="backtest")

    @staticmethod
    def _summary(payload: object) -> str:
        """Build a one-line summary from a ``BacktestResult``."""
        # BacktestResult exposes a nested ``metrics`` object with total_return.
        metrics = getattr(payload, "metrics", None)
        total_return = (
            getattr(metrics, "total_return", None) if metrics is not None
            else getattr(payload, "total_return", None)
        )
        if total_return is None:
            return "Backtest complete."
        return f"Backtest done · total return {float(total_return) * 100:.2f}%"
