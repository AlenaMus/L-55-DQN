"""Host-side CPU/RAM telemetry sampler using psutil."""

from __future__ import annotations

import os
from dataclasses import dataclass

import psutil


@dataclass(frozen=True)
class SystemSample:
    """One reading of host CPU and process RSS.

    Attributes:
        memory_mb: Resident-set size of the current Python process in MiB.
        cpu_pct: System-wide CPU utilization in percent (0..100).
    """

    memory_mb: float
    cpu_pct: float


class SystemMonitor:
    """Lightweight CPU/RAM sampler bound to the current process."""

    def __init__(self) -> None:
        """Create the monitor and prime psutil's CPU baseline."""
        self._proc = psutil.Process(os.getpid())
        # Prime cpu_percent so the first real sample is non-zero.
        psutil.cpu_percent(interval=None)

    def sample(self) -> SystemSample:
        """Take a fresh telemetry reading.

        Returns:
            SystemSample with the current process RSS (MiB) and CPU %.
        """
        rss_bytes = self._proc.memory_info().rss
        memory_mb = float(rss_bytes) / (1024.0 * 1024.0)
        cpu_pct = float(psutil.cpu_percent(interval=None))
        return SystemSample(memory_mb=memory_mb, cpu_pct=cpu_pct)
