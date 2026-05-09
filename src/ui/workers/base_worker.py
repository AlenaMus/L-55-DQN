"""Common base for QObject workers running on a dedicated QThread.

Each subclass declares Qt signals ``started/progress(int)/message(str)/
finished(payload)/error(str)`` and overrides :meth:`run`. Cancellation is
exposed via a thread-safe flag (``cancel()`` / ``is_cancelled()``).

Workers never create or mutate other QObjects — they only emit signals,
which Qt delivers to UI-thread slots via ``QueuedConnection``.
"""

from __future__ import annotations

import threading
import traceback
from typing import Optional

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from src.backend.utils.logger import get_logger

_log = get_logger("dqn.ui.worker")


class BaseWorker(QObject):
    """Base class providing the cancel flag and thread plumbing."""

    started = pyqtSignal()
    progress = pyqtSignal(int)
    message = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self) -> None:
        """Initialize the cancel event and thread reference."""
        super().__init__()
        self._cancel_event = threading.Event()
        self._thread: Optional[QThread] = None

    def emit_error(self, exc: BaseException, *, where: str = "") -> None:
        """Log a full traceback and emit a short ``error`` signal.

        The toast/status-bar receivers see a one-liner; the full traceback
        lands in ``logs/dqn-trader.log`` for post-mortem diagnosis.
        """
        kind = type(exc).__name__
        short = f"{kind}: {exc}" if str(exc) else kind
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        _log.error("%s%s — %s\n%s", f"[{where}] " if where else "", kind, exc, tb)
        self.error.emit(short)

    def cancel(self) -> None:
        """Request cancellation; the worker checks the flag between steps."""
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        """Return True iff cancellation was requested."""
        return self._cancel_event.is_set()

    def reset_cancel(self) -> None:
        """Clear the cancel flag before re-running."""
        self._cancel_event.clear()

    def attach_thread(self, thread: QThread) -> None:
        """Record the thread used to run this worker (for join in shutdown)."""
        self._thread = thread

    def thread_handle(self) -> Optional[QThread]:
        """Return the attached :class:`QThread` if any."""
        return self._thread

    def run(self) -> None:  # pragma: no cover - abstract
        """Override in subclasses to perform the long-running work."""
        raise NotImplementedError
