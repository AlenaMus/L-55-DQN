"""Centralized color constants for the dark theme.

These tokens are imported by widgets that draw outside Qt Style Sheets
(e.g. pyqtgraph CandleItem). Stylesheet-driven widgets should reference
the QSS file rather than hard-coding hex values.
"""

from __future__ import annotations

# --- chart palette --------------------------------------------------------
BG_BLACK: str = "#000000"
GRID_GREY: str = "#2A2A2A"
CANDLE_GREEN: str = "#00C853"
CANDLE_RED: str = "#D50000"
FUTURE_OVERLAY: str = "#00E5FF"

# --- panel palette --------------------------------------------------------
PANEL_BG: str = "#1E1E1E"
PANEL_BORDER: str = "#3A3A3A"
TEXT_PRIMARY: str = "#FFFFFF"
TEXT_SECONDARY: str = "#B0B0B0"

# --- semantic action palette ---------------------------------------------
ACTION_BUY: str = CANDLE_GREEN
ACTION_SELL: str = CANDLE_RED
ACTION_HOLD: str = "#FFB300"
ACTION_WAITING: str = "#9E9E9E"

# --- telemetry threshold palette -----------------------------------------
TELE_OK: str = CANDLE_GREEN
TELE_WARN: str = "#FFB300"
TELE_CRIT: str = CANDLE_RED


def action_color(action: str) -> str:
    """Map a textual action to its display color.

    Args:
        action: One of ``"BUY"``, ``"SELL"``, ``"HOLD"``, ``"WAITING"``.

    Returns:
        Hex string color. Unknown actions fall back to the WAITING grey.
    """
    table = {
        "BUY": ACTION_BUY,
        "SELL": ACTION_SELL,
        "HOLD": ACTION_HOLD,
        "WAITING": ACTION_WAITING,
    }
    return table.get(action.upper(), ACTION_WAITING)


def gpu_util_color(util_pct: float) -> str:
    """Pick a color for GPU utilization based on saturation thresholds.

    Args:
        util_pct: GPU utilization in percent, 0..100.

    Returns:
        Hex color: green <50%, amber 50-90%, red >=90%.
    """
    if util_pct >= 90.0:
        return TELE_CRIT
    if util_pct >= 50.0:
        return TELE_WARN
    return TELE_OK


def vram_saturation_color(used: float, total: float) -> str:
    """Pick a color for VRAM saturation.

    Args:
        used: Used VRAM in MiB.
        total: Total VRAM in MiB.

    Returns:
        Hex color: green <70%, amber 70-90%, red >=90%.
    """
    if total <= 0:
        return TELE_OK
    pct = 100.0 * used / total
    if pct >= 90.0:
        return TELE_CRIT
    if pct >= 70.0:
        return TELE_WARN
    return TELE_OK
