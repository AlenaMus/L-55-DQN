"""System telemetry panel — Memory / CPU / GPU labels.

The GPU device name is supplied once at construction time (cached at app
startup via pynvml). Each ``update`` call only refreshes the live counters.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from src.ui.styles.colors import gpu_util_color, vram_saturation_color


class TelemetryPanel(QFrame):
    """QFrame holding three telemetry labels."""

    def __init__(self, gpu_name: str = "unknown", parent: Optional[QWidget] = None) -> None:
        """Construct the panel with zeroed counters and the cached GPU name.

        Args:
            gpu_name: Device name string from pynvml.
            parent: Optional Qt parent.
        """
        super().__init__(parent)
        self.setObjectName("card")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._gpu_name = gpu_name

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)

        title = QLabel("System Telemetry")
        title.setObjectName("cardTitle")
        layout.addWidget(title)

        self._memory_label = QLabel("Memory: 0 MB")
        self._cpu_label = QLabel("CPU: 0%")
        self._gpu_label = QLabel(f"GPU: {gpu_name} 0% | VRAM 0/0 MiB")
        for lbl in (self._memory_label, self._cpu_label, self._gpu_label):
            layout.addWidget(lbl)

    def update_sample(
        self,
        memory_mb: float,
        cpu_pct: float,
        gpu_pct: float,
        vram_used: float,
        vram_total: float,
    ) -> None:
        """Refresh the three labels with a fresh telemetry sample.

        Args:
            memory_mb: Process RSS in MiB.
            cpu_pct: System CPU utilization, 0..100.
            gpu_pct: Device utilization, 0..100.
            vram_used: Used VRAM in MiB.
            vram_total: Total VRAM in MiB.
        """
        self._memory_label.setText(f"Memory: {memory_mb:.0f} MB")
        self._cpu_label.setText(f"CPU: {cpu_pct:.0f}%")
        self._gpu_label.setText(
            f"GPU: {self._gpu_name} {gpu_pct:.0f}% | VRAM "
            f"{vram_used:.0f}/{vram_total:.0f} MiB"
        )
        gpu_color = gpu_util_color(gpu_pct)
        vram_color = vram_saturation_color(vram_used, vram_total)
        # Color the GPU label with the worst of the two.
        worst = vram_color if vram_color == "#D50000" else gpu_color
        self._gpu_label.setStyleSheet(f"color: {worst};")

    def gpu_name(self) -> str:
        """Return the cached GPU device name."""
        return self._gpu_name

    def memory_text(self) -> str:
        """Current memory label (for tests)."""
        return self._memory_label.text()

    def cpu_text(self) -> str:
        """Current CPU label (for tests)."""
        return self._cpu_label.text()

    def gpu_text(self) -> str:
        """Current GPU label (for tests)."""
        return self._gpu_label.text()
