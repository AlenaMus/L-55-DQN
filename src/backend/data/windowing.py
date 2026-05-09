"""Sliding-window builder for the (N, 30, 10) tensor input (PRD 1 §2.7).

Windows that would cross the train/test boundary are dropped because each
split is windowed independently — that's the contract.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backend.utils._typing import FloatArr
from src.backend.utils.constants import (
    BASE_FEATURE_NAMES,
    FEATURES_COUNT,
    PORTFOLIO_FEATURE_NAMES,
    WINDOW_SIZE,
)
from src.backend.utils.exceptions import ShapeMismatch


def make_windows(df: pd.DataFrame, window_size: int = WINDOW_SIZE) -> FloatArr:
    """Build a ``(N, window_size, 10)`` ``float32`` array of feature windows.

    The 10 columns are: 8 base features in canonical order followed by 2
    portfolio slots (``position`` and ``unrealised_pnl``). Portfolio columns
    are zero-filled here; the trading environment overwrites them at step time.

    Args:
        df: A DataFrame already passed through scaling.
        window_size: Number of historical bars per window. Defaults to
            :data:`WINDOW_SIZE`.

    Returns:
        ``np.ndarray`` of shape ``(N, window_size, 10)`` and dtype ``float32``.
        Returns an empty array of the right shape if too few rows are present.

    Raises:
        ShapeMismatch: If a base feature column is missing from ``df``.
    """
    feat_cols: list[str] = list(BASE_FEATURE_NAMES) + list(PORTFOLIO_FEATURE_NAMES)
    for c in BASE_FEATURE_NAMES:
        if c not in df.columns:
            raise ShapeMismatch(f"missing required feature column '{c}'")
    work = df.copy()
    for c in PORTFOLIO_FEATURE_NAMES:
        if c not in work.columns:
            work[c] = 0.0
    matrix = work[feat_cols].to_numpy(dtype=np.float32)
    n_rows = matrix.shape[0]
    if n_rows < window_size:
        return np.empty((0, window_size, FEATURES_COUNT), dtype=np.float32)
    n_windows = n_rows - window_size + 1
    out = np.empty((n_windows, window_size, FEATURES_COUNT), dtype=np.float32)
    for i in range(n_windows):
        out[i] = matrix[i : i + window_size]
    return out
