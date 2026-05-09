"""GPU telemetry sampler backed by NVIDIA Management Library (pynvml).

The device name is queried once at construction time and cached. Subsequent
``sample()`` calls only hit the live counters (utilization, memory).

Process-local VRAM peak comes from ``torch.cuda.max_memory_allocated`` so
training runs see a tight upper-bound rather than the host-wide total.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GpuSample:
    """One pynvml + torch GPU reading.

    Attributes:
        name: Cached device name (e.g. "NVIDIA GeForce RTX 5080").
        util_pct: Device utilization percent (0..100).
        vram_used_mib: Used VRAM in MiB on this device.
        vram_total_mib: Total VRAM in MiB on this device.
        process_peak_mib: torch.cuda.max_memory_allocated (MiB) for this process.
    """

    name: str
    util_pct: float
    vram_used_mib: float
    vram_total_mib: float
    process_peak_mib: float


class GpuMonitor:
    """Cached pynvml handle that emits GPU telemetry samples."""

    def __init__(self, device_index: int = 0) -> None:
        """Initialize NVML and cache device name + handle.

        Args:
            device_index: Zero-based GPU index, defaults to 0.

        Raises:
            RuntimeError: If pynvml fails to initialize or no device exists.
        """
        import pynvml  # imported lazily so unit tests can patch
        self._nvml = pynvml
        self._nvml.nvmlInit()
        if self._nvml.nvmlDeviceGetCount() <= device_index:
            raise RuntimeError(f"No NVIDIA GPU at index {device_index}")
        self._handle = self._nvml.nvmlDeviceGetHandleByIndex(device_index)
        raw_name = self._nvml.nvmlDeviceGetName(self._handle)
        self._name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else raw_name
        self._index = device_index

    @property
    def name(self) -> str:
        """Return the cached device name."""
        return self._name

    @property
    def device_index(self) -> int:
        """Return the device index this monitor is bound to."""
        return self._index

    def sample(self, torch_module: Optional[object] = None) -> GpuSample:
        """Take a GPU telemetry reading.

        Args:
            torch_module: Optional ``torch`` module. When supplied,
                ``torch_module.cuda.max_memory_allocated`` is sampled and
                converted to MiB for the process-local peak.

        Returns:
            A :class:`GpuSample` with util %, VRAM used/total, and the
            torch-reported per-process peak (0.0 when torch is unavailable).
        """
        util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
        mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        used_mib = float(mem.used) / (1024.0 * 1024.0)
        total_mib = float(mem.total) / (1024.0 * 1024.0)
        peak_mib = 0.0
        if torch_module is not None:
            try:
                peak_mib = float(torch_module.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            except Exception:  # pragma: no cover - torch oddities
                peak_mib = 0.0
        return GpuSample(
            name=self._name,
            util_pct=float(util.gpu),
            vram_used_mib=used_mib,
            vram_total_mib=total_mib,
            process_peak_mib=peak_mib,
        )

    def shutdown(self) -> None:
        """Release the NVML library. Safe to call multiple times."""
        try:
            self._nvml.nvmlShutdown()
        except Exception:  # pragma: no cover
            pass
