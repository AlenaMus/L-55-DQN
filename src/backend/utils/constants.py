"""Project-wide binding constants.

These values are referenced everywhere and any drift between modules MUST
fail loudly at the SDK boundary.
"""
from __future__ import annotations

from typing import Final

# --- Window/feature shape (PRD 1 §2.6, §2.7) ---------------------------------
WINDOW_SIZE: Final[int] = 30
"""Sliding-window length in bars. Each observation has this many timesteps."""

FEATURES_COUNT: Final[int] = 10
"""Per-bar feature dimensionality: 8 indicators + 2 portfolio slots."""

BASE_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "log_return",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_pct",
    "vwap_dist",
    "volume_norm",
)
"""Names of the 8 indicator features in canonical column order."""

PORTFOLIO_FEATURE_NAMES: Final[tuple[str, ...]] = ("position", "unrealised_pnl")
"""Names of the 2 runtime-overwritten portfolio slots (last two columns)."""

WARMUP_BARS: Final[int] = 33
"""Bars dropped before windowing so MACD/MACD-signal warm-up never leaks NaN."""

# --- Action space (PRD 2 §2.1) -----------------------------------------------
ACTION_BUY: Final[int] = 0
ACTION_SELL: Final[int] = 1
ACTION_HOLD: Final[int] = 2
NUM_ACTIONS: Final[int] = 3
ACTION_NAMES: Final[tuple[str, ...]] = ("BUY", "SELL", "HOLD")

# --- Trading env defaults (overridable from setup.json) ----------------------
DEFAULT_TRANSACTION_COST_BPS: Final[float] = 5.0  # 0.05%
DEFAULT_INITIAL_CASH: Final[float] = 10_000.0

# --- Training defaults (overridable from setup.json) -------------------------
DEFAULT_GAMMA: Final[float] = 0.99
DEFAULT_TAU: Final[float] = 0.005
DEFAULT_LR: Final[float] = 1e-4
DEFAULT_REPLAY_CAPACITY: Final[int] = 100_000
DEFAULT_BATCH_SIZE: Final[int] = 64
DEFAULT_EPISODES: Final[int] = 200
DEFAULT_GRAD_CLIP_NORM: Final[float] = 10.0
DEFAULT_SEED: Final[int] = 42

# --- Inference / Vscore (PRD 2 §2.6) -----------------------------------------
DEFAULT_FUTURE_OVERLAY_STEPS: Final[int] = 20
VSCORE_MIN: Final[float] = 0.0
VSCORE_MAX: Final[float] = 100.0
