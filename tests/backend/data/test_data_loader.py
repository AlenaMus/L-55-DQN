"""3-tier fetch chain tests with mocked yfinance and CSV fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

from src.backend.data import data_loader
from src.backend.utils.paths import csv_fallback_path, parquet_path


def _ohlcv(n: int = 60, seed: int = 0) -> pd.DataFrame:
    """Generate a synthetic OHLCV DataFrame.

    Args:
        n: Number of rows.
        seed: RNG seed.

    Returns:
        DataFrame indexed by date with the standard columns.
    """
    rng = np.random.default_rng(seed)
    closes = 100 + np.cumsum(rng.normal(0, 1, size=n))
    df = pd.DataFrame({
        "Open": closes + rng.normal(0, 0.5, n),
        "High": closes + np.abs(rng.normal(0, 1, n)),
        "Low": closes - np.abs(rng.normal(0, 1, n)),
        "Close": closes,
        "Volume": rng.integers(1_000, 10_000, n).astype(float),
    }, index=pd.date_range("2020-01-01", periods=n, freq="D"))
    df.index.name = "Date"
    return df


def test_tier1_parquet_cache_hit(tmp_path: Path, monkeypatch: Any) -> None:
    """Tier 1: parquet cache hit returns the cached frame without yfinance."""
    monkeypatch.setattr(
        "src.backend.utils.paths.data_raw_dir", lambda: tmp_path
    )
    df = _ohlcv()
    pq = tmp_path / "X_2020-01-01_2020-03-01.parquet"
    df.to_parquet(pq, compression="snappy")
    out = data_loader.fetch("X", "2020-01-01", "2020-03-01")
    assert len(out) == len(df)


def test_tier3_csv_fallback_when_yf_fails(tmp_path: Path, monkeypatch: Any) -> None:
    """When parquet missing AND yfinance fails, CSV fallback is used."""
    monkeypatch.setattr("src.backend.utils.paths.data_raw_dir", lambda: tmp_path)
    df = _ohlcv()
    csv = csv_fallback_path("Y")
    df_to_save = df.reset_index()
    df_to_save.to_csv(csv, index=False)
    with mock.patch(
        "src.backend.data.yfinance_fetcher.fetch", side_effect=RuntimeError("net down")
    ):
        out = data_loader.fetch("Y", "2020-01-01", "2020-03-01")
    assert len(out) > 0


def test_tier2_yfinance_caches_to_parquet(tmp_path: Path, monkeypatch: Any) -> None:
    """Tier 2: a successful yfinance call writes the parquet cache."""
    monkeypatch.setattr("src.backend.utils.paths.data_raw_dir", lambda: tmp_path)
    df = _ohlcv()
    with mock.patch("src.backend.data.yfinance_fetcher.fetch", return_value=df):
        data_loader.fetch("Z", "2020-01-01", "2020-03-01")
    assert parquet_path("Z", "2020-01-01", "2020-03-01").exists()
