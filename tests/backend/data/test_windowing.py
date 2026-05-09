"""Windowing tests: shape contract and edge cases."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backend.data.windowing import make_windows
from src.backend.utils.constants import (
    BASE_FEATURE_NAMES,
    FEATURES_COUNT,
    PORTFOLIO_FEATURE_NAMES,
    WINDOW_SIZE,
)


def _scaled_df(n: int = 100) -> pd.DataFrame:
    """Return a DataFrame with the 8 base feature columns filled with values.

    Args:
        n: Number of rows.

    Returns:
        DataFrame with the 8 base feature columns as ``float`` series.
    """
    rng = np.random.default_rng(0)
    cols = {c: rng.uniform(0, 1, n) for c in BASE_FEATURE_NAMES}
    return pd.DataFrame(cols)


def test_make_windows_shape() -> None:
    """Output shape is ``(n - W + 1, W, 10)`` and float32."""
    df = _scaled_df(100)
    w = make_windows(df)
    assert w.shape == (100 - WINDOW_SIZE + 1, WINDOW_SIZE, FEATURES_COUNT)
    assert w.dtype == np.float32


def test_make_windows_too_few_rows_returns_empty() -> None:
    """Fewer than ``WINDOW_SIZE`` rows returns an empty (0, W, 10) array."""
    df = _scaled_df(WINDOW_SIZE - 1)
    w = make_windows(df)
    assert w.shape == (0, WINDOW_SIZE, FEATURES_COUNT)


def test_portfolio_columns_zero_filled() -> None:
    """Last two columns are zero-filled when missing from ``df``."""
    df = _scaled_df(50)
    w = make_windows(df)
    assert np.all(w[:, :, -1] == 0.0)
    assert np.all(w[:, :, -2] == 0.0)


def test_portfolio_columns_passthrough_if_present() -> None:
    """If portfolio columns are present in ``df`` they pass through unchanged."""
    df = _scaled_df(50)
    df[PORTFOLIO_FEATURE_NAMES[0]] = 0.5
    df[PORTFOLIO_FEATURE_NAMES[1]] = 0.25
    w = make_windows(df)
    assert np.allclose(w[:, :, -2], 0.5)
    assert np.allclose(w[:, :, -1], 0.25)
