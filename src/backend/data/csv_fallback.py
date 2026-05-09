"""Tier-3 of the data fetch chain — local CSV fallback (PRD 1 §2.5).

Used only when the parquet cache is empty *and* the live yfinance call has
failed. Reads ``data/raw/{ticker}.csv`` and returns a DataFrame in the same
shape as the yfinance fetcher.
"""
from __future__ import annotations

import pandas as pd

from src.backend.utils.exceptions import DataUnavailable
from src.backend.utils.logger import get_logger
from src.backend.utils.paths import csv_fallback_path

_log = get_logger("dqn.csv_fallback")
_REQUIRED = ("Open", "High", "Low", "Close", "Volume")


def has_fallback(ticker: str) -> bool:
    """Return True if a local CSV fallback exists for ``ticker``.

    Args:
        ticker: Uppercase ticker symbol.

    Returns:
        True iff ``data/raw/{ticker}.csv`` exists.
    """
    return csv_fallback_path(ticker).exists()


def load(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Load a CSV fallback and slice it to ``[start, end]``.

    Args:
        ticker: Uppercase ticker symbol.
        start: ISO start date.
        end: ISO end date (exclusive, matching yfinance convention).

    Returns:
        OHLCV DataFrame indexed by ``Date`` with columns
        ``[Open, High, Low, Close, Volume]``.

    Raises:
        DataUnavailable: If the file does not exist or has no rows in range.
    """
    p = csv_fallback_path(ticker)
    if not p.exists():
        raise DataUnavailable(f"No CSV fallback at {p} for {ticker}")
    _log.info("CSV fallback %s -> %s", ticker, p)
    df = pd.read_csv(p)
    if "Date" not in df.columns:
        raise DataUnavailable(f"CSV fallback {p} is missing the 'Date' column")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise DataUnavailable(f"CSV fallback {p} missing columns: {missing}")
    df = df[list(_REQUIRED)].astype("float64")
    sliced = df.loc[(df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end))]
    if len(sliced) == 0:
        raise DataUnavailable(
            f"CSV fallback {p} has no rows in range {start}..{end}"
        )
    return sliced
