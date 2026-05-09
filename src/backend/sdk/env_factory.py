"""Helper: turn a :class:`PreparedData` into a :class:`TradingEnv` for one split."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.backend.env.trading_env import TradingEnv
from src.backend.sdk.prepared_data import PreparedData
from src.backend.utils.constants import WINDOW_SIZE


def build_env(prepared: PreparedData, split: str, env_cfg: dict[str, Any]) -> TradingEnv:
    """Build a :class:`TradingEnv` over the train or test split.

    Args:
        prepared: Result of :func:`prepare`.
        split: ``'train'`` or ``'test'``.
        env_cfg: ``setup.json["env"]`` sub-dict.

    Returns:
        A new :class:`TradingEnv`.

    Raises:
        ValueError: If ``split`` is not one of the accepted values.
    """
    if split == "train":
        windows = prepared.train_windows
        df = prepared.train_df
    elif split == "test":
        windows = prepared.test_windows
        df = prepared.test_df
    else:
        raise ValueError(f"split must be 'train' or 'test'; got {split!r}")
    ohlcv = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    return TradingEnv(
        windows=np.ascontiguousarray(windows),
        ohlcv_slice=ohlcv.iloc[WINDOW_SIZE - 1 :],
        transaction_cost_bps=float(env_cfg["transaction_cost_bps"]),
        reward_mode=str(env_cfg["reward_mode"]),
    )
