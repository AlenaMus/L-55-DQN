"""Background worker that calls ``sdk.train``.

The real :class:`TradingSDK` exposes ``train(ticker, start, end,
force_retrain=False, episodes=None)`` and does NOT take a progress
callback. Cache hits are detected by pre-checking
``checkpoint.has_checkpoint`` so the UI can show ``"loaded cached model"``
in the status bar (PRD 3 §2.1).
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import pyqtSignal

from src.ui.workers.base_worker import BaseWorker


class TrainWorker(BaseWorker):
    """Run :meth:`TradingSDK.train` off the UI thread."""

    finished = pyqtSignal(object)

    def __init__(
        self,
        sdk: Any,
        ticker: str,
        start: str,
        end: str,
        prepared: object | None = None,
    ) -> None:
        """Capture SDK and parameters for the upcoming train run.

        Args:
            sdk: The TradingSDK instance.
            ticker: Symbol being trained.
            start: ISO start date.
            end: ISO end date.
            prepared: Unused; retained for backwards compatibility with
                older AppController call sites.
        """
        super().__init__()
        self._sdk = sdk
        self._ticker = ticker
        self._start = start
        self._end = end
        self._prepared = prepared

    def run(self) -> None:
        """Train (or load cached) and emit progress/finished/error."""
        self.started.emit()
        cached = self._cache_hit()
        self.message.emit(
            f"Loading cached model for {self._ticker}…" if cached
            else f"Training {self._ticker}…"
        )
        try:
            payload = self._sdk.train(
                self._ticker, self._start, self._end,
                progress_cb=self._on_progress,
                cancel_cb=self.is_cancelled,
            )
            if self.is_cancelled():
                self.message.emit("Training cancelled.")
                self.finished.emit(None)
                return
            self.message.emit("loaded cached model" if cached else "Training complete.")
            self.finished.emit(payload)
        except TypeError:
            # Older SDKs without the kwargs — retry positional, no progress.
            try:
                payload = self._sdk.train(self._ticker, self._start, self._end)
                self.message.emit("Training complete.")
                self.finished.emit(payload)
            except Exception as exc:  # noqa: BLE001
                self.emit_error(exc, where="train(positional fallback)")
        except Exception as exc:  # noqa: BLE001
            self.emit_error(exc, where="train")

    def _on_progress(self, episode: int, total: int, loss: float, vram_mib: float) -> None:
        """Forward Trainer progress to Qt signals.

        Format matches PRD 3 §2.4: ``"step k/N · loss x.xx · VRAM y MiB"``.
        Emits a percentage on the ``progress`` signal too so the status-bar
        progress bar can switch from indeterminate to determinate.
        """
        if total > 0:
            self.progress.emit(max(0, min(100, int(round(100.0 * episode / total)))))
        self.message.emit(
            f"step {int(episode)}/{int(total)} · loss {float(loss):.2f} · VRAM {int(vram_mib)} MiB"
        )

    def _cache_hit(self) -> bool:
        """Return True iff both ``.pt`` and meta JSON exist for the run key.

        Uses :mod:`src.backend.utils.paths` (torch-free) directly so the
        first cache check on the worker thread doesn't pay the torch
        import cost.
        """
        try:
            from src.backend.utils.paths import checkpoint_path, meta_path
        except Exception:  # noqa: BLE001
            return False
        try:
            return (
                checkpoint_path(self._ticker, self._start, self._end).exists()
                and meta_path(self._ticker, self._start, self._end).exists()
            )
        except Exception:  # noqa: BLE001
            return False
