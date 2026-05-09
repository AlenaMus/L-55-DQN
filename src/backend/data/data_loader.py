"""Three-tier fetch chain: parquet cache -> yfinance -> CSV fallback (PRD 1 §2.5)."""
from __future__ import annotations

import pandas as pd

from src.backend.data import csv_fallback, yfinance_fetcher
from src.backend.utils.exceptions import DataUnavailable
from src.backend.utils.logger import get_logger
from src.backend.utils.paths import parquet_path

_log = get_logger("dqn.data_loader")


def fetch(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Resolve OHLCV bars through the canonical 3-tier chain.

    Order of attempts:

    1. Parquet cache at ``data/raw/{ticker}_{start}_{end}.parquet``.
    2. Live ``yfinance.download`` via the gatekeeper. Result is cached.
    3. Per-ticker CSV fallback at ``data/raw/{ticker}.csv``.

    Args:
        ticker: Uppercase ticker symbol.
        start: ISO ``YYYY-MM-DD`` start.
        end: ISO ``YYYY-MM-DD`` end (exclusive).
        interval: Bar interval; daily ``'1d'`` is the only supported value.
        use_cache: When False, skip tier 1 and force a live/fallback fetch.

    Returns:
        Clean OHLCV DataFrame indexed by ``Date``.

    Raises:
        DataUnavailable: If all three tiers fail.
    """
    pq = parquet_path(ticker, start, end)
    if use_cache and pq.exists():
        try:
            df = pd.read_parquet(pq)
            if len(df) > 0:
                _log.info("parquet cache hit %s -> %d rows", pq.name, len(df))
                return df
        except Exception as exc:  # pragma: no cover - corrupt file edge
            _log.warning("parquet read failed (%s); falling through", exc)

    yf_err: Exception | None = None
    try:
        df = yfinance_fetcher.fetch(ticker, start, end, interval)
        if len(df) > 0:
            yfinance_fetcher.write_parquet(df, pq)
            _log.info("yfinance OK %s -> %d rows; cached %s", ticker, len(df), pq.name)
            return df
    except Exception as exc:
        yf_err = exc
        _log.warning("yfinance fetch failed for %s: %s", ticker, exc)

    if csv_fallback.has_fallback(ticker):
        return csv_fallback.load(ticker, start, end)

    raise DataUnavailable(
        f"All fetch tiers failed for {ticker} {start}..{end}. "
        f"Last yfinance error: {yf_err}. No CSV fallback at "
        f"data/raw/{ticker}.csv."
    )
