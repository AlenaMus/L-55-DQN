"""Feature engineering: 8 indicator features + 2 portfolio slots (PRD 1 §2.6).

Output columns, in canonical order matching ``BASE_FEATURE_NAMES`` +
``PORTFOLIO_FEATURE_NAMES``::

    log_return, rsi_14, macd, macd_signal, macd_hist, bb_pct, vwap_dist,
    volume_norm, position, unrealised_pnl

All 8 base features are min-max scaled to ``[0, 1]`` using statistics fit on
the **training split only** (no leakage). The two portfolio slots are filled
with ``0.0`` here and overwritten by the trading environment at step time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas_ta as ta
from sklearn.preprocessing import MinMaxScaler  # type: ignore[import-untyped]

from src.backend.utils.constants import BASE_FEATURE_NAMES, WARMUP_BARS

_BB_LEN = 20
_BB_STD = 2.0
_RSI_LEN = 14
_MACD_FAST, _MACD_SLOW, _MACD_SIGNAL = 12, 26, 9
_VWAP_LEN = 20


@dataclass
class FittedScaler:
    """Min-max scaler fit on the training split, applied to every split."""

    scaler: MinMaxScaler
    feature_names: tuple[str, ...]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale ``df[feature_names]`` to ``[0, 1]`` using fitted stats.

        Args:
            df: DataFrame containing every column in ``feature_names``.

        Returns:
            A copy of ``df`` with the feature columns replaced by scaled values.
        """
        out = df.copy()
        out[list(self.feature_names)] = self.scaler.transform(
            df[list(self.feature_names)].to_numpy(dtype=np.float64)
        )
        return out


def compute_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Add the 8 base indicator columns to an OHLCV frame.

    Args:
        ohlcv: DataFrame indexed by Date with columns
            ``[Open, High, Low, Close, Volume]``.

    Returns:
        DataFrame with the original OHLCV plus all eight base features. Rows
        with any NaN in the indicator columns are dropped (warm-up).
    """
    df = ohlcv.copy()
    close = df["Close"]
    df["log_return"] = np.log(close / close.shift(1))
    df["rsi_14"] = ta.rsi(close, length=_RSI_LEN)
    macd_df = ta.macd(close, fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL)
    df["macd"] = macd_df.iloc[:, 0]
    df["macd_hist"] = macd_df.iloc[:, 1]
    df["macd_signal"] = macd_df.iloc[:, 2]
    bb = ta.bbands(close, length=_BB_LEN, lower_std=_BB_STD, upper_std=_BB_STD)
    # Last col is BBP (Bollinger %B) per pandas_ta convention.
    df["bb_pct"] = bb.iloc[:, -1]
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    pv = typical * df["Volume"]
    vwap = pv.rolling(window=_VWAP_LEN, min_periods=_VWAP_LEN).sum() / df[
        "Volume"
    ].rolling(window=_VWAP_LEN, min_periods=_VWAP_LEN).sum()
    df["vwap_dist"] = (df["Close"] - vwap) / vwap
    vol_mean = df["Volume"].rolling(window=20, min_periods=20).mean()
    vol_std = df["Volume"].rolling(window=20, min_periods=20).std(ddof=0)
    df["volume_norm"] = (df["Volume"] - vol_mean) / vol_std.replace(0, np.nan)
    df = df.iloc[WARMUP_BARS:].copy()
    df = df.dropna(subset=list(BASE_FEATURE_NAMES))
    return df


def fit_scaler(train_df: pd.DataFrame) -> FittedScaler:
    """Fit a min-max scaler on the train slice's 8 base features.

    Args:
        train_df: Training-split DataFrame produced by :func:`compute_indicators`.

    Returns:
        A :class:`FittedScaler` carrying scaler + feature name order.
    """
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(train_df[list(BASE_FEATURE_NAMES)].to_numpy(dtype=np.float64))
    return FittedScaler(scaler=scaler, feature_names=BASE_FEATURE_NAMES)


def apply_scaler(df: pd.DataFrame, fitted: FittedScaler) -> pd.DataFrame:
    """Convenience wrapper: ``fitted.transform(df)``.

    Args:
        df: DataFrame to transform.
        fitted: Result of :func:`fit_scaler`.

    Returns:
        Scaled DataFrame copy.
    """
    return fitted.transform(df)
