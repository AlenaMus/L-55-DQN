"""Reasoning text tests: clauses fire on extreme indicator values."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backend.inference.reasoning import build


def _features(rsi: float = 50.0, bb_pct: float = 0.5, macd_hist: float = 0.0) -> pd.DataFrame:
    """Build a 30-row feature DataFrame holding constant indicator values.

    Args:
        rsi: RSI value in every row.
        bb_pct: Bollinger %B value in every row.
        macd_hist: MACD histogram value (kept constant -> no cross).

    Returns:
        DataFrame with the columns reasoning needs.
    """
    n = 30
    return pd.DataFrame({
        "rsi_14": np.full(n, rsi),
        "macd": np.full(n, 0.5),
        "macd_signal": np.full(n, 0.5 - macd_hist),
        "bb_pct": np.full(n, bb_pct),
    })


def _ohlcv(volume_last: float = 1000.0) -> pd.DataFrame:
    """Build a 30-row OHLCV DataFrame.

    Args:
        volume_last: Volume on the last bar (used for spike detection).

    Returns:
        DataFrame with Volume + Close columns.
    """
    n = 30
    vols = np.full(n, 1000.0)
    vols[-1] = volume_last
    return pd.DataFrame({"Close": np.full(n, 100.0), "Volume": vols})


def test_no_clear_signal_default() -> None:
    """All-neutral indicator values yield the fallback string."""
    out = build(_features(), _ohlcv())
    assert out == "No clear signal."


def test_rsi_oversold_clause() -> None:
    """RSI < 30 fires the oversold clause."""
    out = build(_features(rsi=24.6), _ohlcv())
    assert "Oversold" in out and "24.6" in out


def test_rsi_overbought_clause() -> None:
    """RSI > 70 fires the overbought clause."""
    out = build(_features(rsi=82.1), _ohlcv())
    assert "Overbought" in out


def test_bb_extreme_lower() -> None:
    """%B < 0.05 fires the lower-band clause."""
    out = build(_features(bb_pct=0.01), _ohlcv())
    assert "lower band" in out


def test_macd_bullish_cross() -> None:
    """A MACD bullish cross between the last two rows fires the clause."""
    n = 30
    df = pd.DataFrame({
        "rsi_14": np.full(n, 50.0),
        "macd": [0.4] * (n - 1) + [0.6],
        "macd_signal": [0.5] * n,
        "bb_pct": np.full(n, 0.5),
    })
    out = build(df, _ohlcv())
    assert "Bullish cross" in out
