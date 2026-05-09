"""Unit tests for the :class:`TelemetryPanel` widget."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")


def test_telemetry_panel_caches_gpu_name(qtbot) -> None:
    """The GPU name passed at construction is shown verbatim."""
    from src.ui.widgets.telemetry_panel import TelemetryPanel

    panel = TelemetryPanel(gpu_name="NVIDIA GeForce RTX 5080")
    qtbot.addWidget(panel)
    assert "NVIDIA GeForce RTX 5080" in panel.gpu_text()


def test_telemetry_panel_update_propagates(qtbot) -> None:
    """``update_sample`` rewrites all three labels."""
    from src.ui.widgets.telemetry_panel import TelemetryPanel

    panel = TelemetryPanel(gpu_name="MockGPU")
    qtbot.addWidget(panel)
    panel.update_sample(memory_mb=512, cpu_pct=15, gpu_pct=45, vram_used=2048, vram_total=16000)
    assert panel.memory_text() == "Memory: 512 MB"
    assert panel.cpu_text() == "CPU: 15%"
    assert "MockGPU" in panel.gpu_text()
    assert "2048/16000 MiB" in panel.gpu_text()


def test_telemetry_panel_color_thresholds(qtbot) -> None:
    """Color helper picks green / amber / red across thresholds."""
    from src.ui.styles.colors import gpu_util_color

    assert gpu_util_color(10) == "#00C853"
    assert gpu_util_color(60) == "#FFB300"
    assert gpu_util_color(95) == "#D50000"
