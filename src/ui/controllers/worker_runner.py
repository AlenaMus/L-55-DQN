"""Helper that moves a :class:`BaseWorker` onto its own QThread.

Centralizing the move + signal-wiring pattern keeps :class:`AppController`
inside the 150-LOC budget mandated by CLAUDE.md §3.1.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from PyQt6.QtCore import Qt, QThread

from src.ui.workers.base_worker import BaseWorker


class ActiveJob:
    """Pair holding the current worker and its thread."""

    def __init__(self, worker: BaseWorker, thread: QThread) -> None:
        """Store references for later cancellation/cleanup."""
        self.worker: Optional[BaseWorker] = worker
        self.thread: Optional[QThread] = thread

    def clear(self) -> None:
        """Forget the worker/thread (called when finished)."""
        self.worker = None
        self.thread = None


def launch(
    worker: BaseWorker,
    *,
    message_slot: Callable[[str], None],
    error_slot: Callable[[str], None],
    finished_slot: Callable[[Any], None],
) -> ActiveJob:
    """Move ``worker`` to a new QThread, wire signals, and start it.

    Args:
        worker: The :class:`BaseWorker` instance.
        message_slot: UI slot for ``message(str)`` updates.
        error_slot: UI slot for ``error(str)`` notifications.
        finished_slot: UI slot for ``finished(payload)`` callbacks.

    Returns:
        An :class:`ActiveJob` referencing the worker + thread for cancellation.
    """
    thread = QThread()
    worker.moveToThread(thread)
    worker.attach_thread(thread)
    thread.started.connect(worker.run)
    worker.message.connect(message_slot, type=Qt.ConnectionType.QueuedConnection)
    worker.error.connect(error_slot, type=Qt.ConnectionType.QueuedConnection)
    worker.finished.connect(finished_slot, type=Qt.ConnectionType.QueuedConnection)
    worker.finished.connect(thread.quit, type=Qt.ConnectionType.QueuedConnection)
    thread.finished.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)
    thread.start()
    return ActiveJob(worker, thread)


def stop(job: ActiveJob, timeout_ms: int = 2000) -> None:
    """Cancel + join a job's worker thread within ``timeout_ms``."""
    if job.worker is not None:
        job.worker.cancel()
    if job.thread is not None and job.thread.isRunning():
        job.thread.quit()
        job.thread.wait(timeout_ms)
    job.clear()
