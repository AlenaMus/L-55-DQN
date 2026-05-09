"""20-step random-walk future-price overlay (PRD 2 §2.6).

Generates a deterministic random-walk-around-last-close projection for the
next ``N=20`` bars and steps it autoregressively through the policy. The
returned arrays start at the last actual close — *no gap discontinuity* —
and are clearly labeled "model belief, not forecast" everywhere they are
displayed.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.backend.training.policy import greedy_action
from src.backend.utils._typing import FloatArr, IntArr
from src.backend.utils.config_loader import get_section
from src.backend.utils.constants import (
    DEFAULT_FUTURE_OVERLAY_STEPS,
    FEATURES_COUNT,
    WINDOW_SIZE,
)
from src.backend.utils.device import amp_dtype_from_str


def project(
    model: nn.Module,
    last_window: FloatArr,
    last_close: float,
    n_steps: int = DEFAULT_FUTURE_OVERLAY_STEPS,
    seed: int = 0,
) -> tuple[FloatArr, IntArr]:
    """Project ``n_steps`` future prices and policy actions.

    Args:
        model: Trained Q-network on ``cuda``.
        last_window: ``(30, 10)`` window for the most recent observation.
        last_close: The last actual close price (ensures continuity).
        n_steps: Number of future bars to project (default 20).
        seed: RNG seed for reproducibility within one prediction call.

    Returns:
        Tuple ``(prices, actions)`` of length ``n_steps`` each. ``prices`` is
        ``float64`` and starts adjacent to ``last_close``; ``actions`` is
        ``int64`` (BUY/SELL/HOLD codes).
    """
    if last_window.shape != (WINDOW_SIZE, FEATURES_COUNT):
        raise ValueError(
            f"last_window must be ({WINDOW_SIZE},{FEATURES_COUNT}); got {last_window.shape}"
        )
    rng = np.random.default_rng(seed)
    amp = amp_dtype_from_str(get_section("model").get("amp_dtype", "bf16"))
    device = torch.device("cuda:0")
    sigma = 0.01  # 1% bar-to-bar log-volatility
    prices = np.empty(n_steps, dtype=np.float64)
    actions = np.empty(n_steps, dtype=np.int64)
    p = float(last_close)
    win = last_window.copy()
    for t in range(n_steps):
        # Random walk around the last close
        step = rng.normal(loc=0.0, scale=sigma)
        p = p * float(np.exp(step))
        prices[t] = p
        # Step the window forward by replacing the last row's log_return slot
        # and rolling the time axis. Indicator columns are noisy estimates
        # held constant to keep this purely illustrative.
        win = np.roll(win, shift=-1, axis=0)
        win[-1] = win[-2]
        win[-1, 0] = float(np.clip(step, -1.0, 1.0))  # log_return slot
        a, _ = greedy_action(model, win, device, amp)
        actions[t] = int(a)
    return prices, actions
