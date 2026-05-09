"""``PreparedData`` dataclass — the artefact returned by ``prepare_data``.

Lives in its own module so the SDK facade stays small (CLAUDE.md §3.1).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.backend.data.preprocessor import FittedScaler
from src.backend.utils._typing import FloatArr


@dataclass
class PreparedData:
    """Bundle returned from ``TradingSDK.prepare_data``.

    Attributes:
        ticker: Uppercase ticker symbol.
        start: ISO start date.
        end: ISO end date.
        is_suggested: Whether the ticker is in the known-tickers list.
        ohlcv: Raw OHLCV DataFrame as returned by the data loader.
        features: DataFrame after indicator computation and scaling. Includes
            the two zeroed portfolio columns appended at the end.
        train_windows: ``(N_train, 30, 10)`` ``float32`` array.
        test_windows: ``(N_test, 30, 10)`` ``float32`` array.
        train_df: Train slice of ``features``.
        test_df: Test slice of ``features``.
        scaler: Fitted min-max scaler from the train split.
        split_train_end: Row index where train ends / test begins.
        meta: Free-form metadata dict (filled by SDK).
    """

    ticker: str
    start: str
    end: str
    is_suggested: bool
    ohlcv: pd.DataFrame
    features: pd.DataFrame
    train_windows: FloatArr
    test_windows: FloatArr
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    scaler: FittedScaler
    split_train_end: int
    meta: dict[str, Any] = field(default_factory=dict)
