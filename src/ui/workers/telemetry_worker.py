"""1 Hz telemetry sampler driven by a QTimer.

Lives on its own QThread; emits a :class:`TelemetrySample` payload every
``interval_ms`` (default 1000). The UI connects ``sample`` via
``QueuedConnection`` so widgets are only mutated on the UI thread.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PyQt6.QtCore import QObject, QTimer, pyqtSignal


@dataclass(frozen=True)
class TelemetrySample:
    """One UI-facing telemetry tick."""

    memory_mb: float
    cpu_pct: float
    gpu_name: str
    gpu_pct: float
    vram_used: float
    vram_total: float
    process_peak_mib: float


class TelemetryWorker(QObject):
    """QObject driven by a QTimer; emits ``sample`` at a fixed cadence."""

    sample = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(
        self,
        system_monitor: object,
        gpu_monitor: object,
        torch_module: Optional[object] = None,
        interval_ms: int = 1000,
    ) -> None:
        """Wire monitors and the timer cadence.

        Args:
            system_monitor: Object with ``sample()`` returning host CPU/RAM.
            gpu_monitor: Object with ``sample(torch_module)`` and ``.name``.
            torch_module: Optional torch module for the per-process peak.
            interval_ms: Timer cadence in milliseconds.
        """
        super().__init__()
        self._sys = system_monitor
        self._gpu = gpu_monitor
        self._torch = torch_module
        self._interval_ms = max(50, int(interval_ms))
        self._timer: Optional[QTimer] = None

    def start(self) -> None:
        """Construct the QTimer (lazy, on the worker's affinity thread)."""
        if self._timer is not None:
            return
        self._timer = QTimer(self)
        self._timer.setInterval(self._interval_ms)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def stop(self) -> None:
        """Stop the QTimer if running."""
        if self._timer is not None:
            self._timer.stop()
            self._timer.deleteLater()
            self._timer = None

    def tick_once(self) -> TelemetrySample:
        """Synchronous helper used by tests; equivalent to one timer tick."""
        return self._build_sample()

    def _tick(self) -> None:
        """QTimer slot — sample monitors and emit the payload."""
        try:
            sample = self._build_sample()
        except Exception as exc:  # noqa: BLE001
            self.error.emit(str(exc))
            return
        self.sample.emit(sample)

    def _build_sample(self) -> TelemetrySample:
        """Read both monitors and assemble a :class:`TelemetrySample`."""
        sys_sample = self._sys.sample()
        gpu_sample = self._gpu.sample(self._torch)
        return TelemetrySample(
            memory_mb=float(sys_sample.memory_mb),
            cpu_pct=float(sys_sample.cpu_pct),
            gpu_name=str(gpu_sample.name),
            gpu_pct=float(gpu_sample.util_pct),
            vram_used=float(gpu_sample.vram_used_mib),
            vram_total=float(gpu_sample.vram_total_mib),
            process_peak_mib=float(gpu_sample.process_peak_mib),
        )
