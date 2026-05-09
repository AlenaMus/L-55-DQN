"""Rule-based reasoning string from the latest indicator values (PRD 2 §2.6).

Clauses fire from the *unscaled* indicator series so the produced string
matches the user's mental model (e.g., "RSI Oversold (24.6)" not "RSI 0.05").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backend.utils.config_loader import get_section


def build(features: pd.DataFrame, ohlcv: pd.DataFrame) -> str:
    """Compose a short reasoning string from the most recent bar.

    Args:
        features: DataFrame with the *unscaled* indicator columns
            (``rsi_14``, ``macd``, ``macd_signal``, ``bb_pct``).
        ohlcv: Aligned OHLCV DataFrame; ``Volume`` is used for z-score.

    Returns:
        A human-readable string. Falls back to ``"No clear signal."`` when
        no clause fires.
    """
    cfg = get_section("inference")
    clauses: list[str] = []
    last = features.iloc[-1]
    rsi = float(last.get("rsi_14", float("nan")))
    if not np.isnan(rsi):
        if rsi < float(cfg["rsi_oversold_threshold"]):
            clauses.append(f"RSI Oversold ({rsi:.1f})")
        elif rsi > float(cfg["rsi_overbought_threshold"]):
            clauses.append(f"RSI Overbought ({rsi:.1f})")
    macd_now = float(last.get("macd", float("nan")))
    sig_now = float(last.get("macd_signal", float("nan")))
    if len(features) >= 2 and not (np.isnan(macd_now) or np.isnan(sig_now)):
        prev = features.iloc[-2]
        macd_prev = float(prev.get("macd", float("nan")))
        sig_prev = float(prev.get("macd_signal", float("nan")))
        if not (np.isnan(macd_prev) or np.isnan(sig_prev)):
            if macd_prev < sig_prev and macd_now >= sig_now:
                clauses.append("MACD Bullish cross")
            elif macd_prev > sig_prev and macd_now <= sig_now:
                clauses.append("MACD Bearish cross")
    bb = float(last.get("bb_pct", float("nan")))
    if not np.isnan(bb):
        if bb < float(cfg["bb_lower_threshold"]):
            clauses.append("Bollinger %B at lower band")
        elif bb > float(cfg["bb_upper_threshold"]):
            clauses.append("Bollinger %B at upper band")
    if "Volume" in ohlcv.columns and len(ohlcv) >= 21:
        recent = ohlcv["Volume"].iloc[-20:].astype(float)
        mu = float(recent.mean())
        sd = float(recent.std(ddof=0))
        if sd > 0.0:
            z = (float(ohlcv["Volume"].iloc[-1]) - mu) / sd
            if z > float(cfg["volume_spike_zscore"]):
                clauses.append(f"Volume spike +{(z * 100.0 / 5.0):.0f}%")
    if not clauses:
        return "No clear signal."
    return ", ".join(clauses)
