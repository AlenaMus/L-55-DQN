"""Tier-2 of the data fetch chain — live ``yfinance`` calls (PRD 1 §2.5).

Every call here MUST be routed through :class:`ApiGatekeeper` via the
``@gated`` decorator. No direct ``yfinance.download`` invocations elsewhere
in the codebase.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.backend.data.api_gatekeeper import gated
from src.backend.utils.logger import get_logger

_log = get_logger("dqn.yfinance")
_REQUIRED = ("Open", "High", "Low", "Close", "Volume")


@gated
def _yf_download(ticker: str, start: str, end: str, interval: str) -> pd.DataFrame:
    """Wrapper around ``yfinance.download`` routed through the gatekeeper.

    Args:
        ticker: Uppercase ticker symbol.
        start: ISO ``YYYY-MM-DD`` start date.
        end: ISO ``YYYY-MM-DD`` end date.
        interval: ``yfinance`` interval string (default ``'1d'``).

    Returns:
        Raw OHLCV DataFrame as returned by yfinance.
    """
    import yfinance as yf  # type: ignore[import-untyped]
    df: pd.DataFrame = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    return df


def fetch(ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
    """Fetch OHLCV bars for one ticker and date range from yfinance.

    Args:
        ticker: Uppercase ticker symbol (e.g. ``'AAPL'``).
        start: ISO ``YYYY-MM-DD`` start date (inclusive).
        end: ISO ``YYYY-MM-DD`` end date (exclusive per yfinance convention).
        interval: Bar interval; daily ``'1d'`` is the only supported value.

    Returns:
        DataFrame with a ``DatetimeIndex`` and columns
        ``[Open, High, Low, Close, Volume]`` (extra columns are dropped).

    Raises:
        RateLimitExceeded: If the gatekeeper exhausts its retry budget.
        ValueError: If yfinance returns an empty frame or missing columns.
    """
    _log.info("yfinance fetch %s %s..%s (%s)", ticker, start, end, interval)
    raw = _yf_download(ticker, start, end, interval)
    return _normalize(raw, ticker)


def _normalize(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Validate column shape and return a clean copy.

    Args:
        raw: DataFrame as returned by yfinance.
        ticker: For error messages.

    Returns:
        Cleaned OHLCV DataFrame.

    Raises:
        ValueError: If required columns are missing.
    """
    if raw is None or len(raw) == 0:
        raise ValueError(f"yfinance returned empty data for {ticker}")
    df = raw.copy()
    # yfinance ≥ 0.2.40 sometimes returns MultiIndex columns; flatten.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"yfinance frame for {ticker} missing columns: {missing}")
    df = df[list(_REQUIRED)].astype("float64")
    df = df.dropna(how="any")
    df.index.name = "Date"
    return df


def write_parquet(df: pd.DataFrame, path: Any) -> None:
    """Persist a clean OHLCV frame to parquet (snappy).

    Args:
        df: OHLCV DataFrame.
        path: Destination ``Path`` or string.
    """
    df.to_parquet(path, compression="snappy")
