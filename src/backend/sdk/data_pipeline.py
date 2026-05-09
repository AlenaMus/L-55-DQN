"""``prepare_data`` pipeline split out of the SDK facade.

Composes ``data_loader`` + ``preprocessor`` + ``splitter`` + ``windowing``
to produce a :class:`PreparedData` for one ``(ticker, start, end)`` triple.
"""
from __future__ import annotations

import pandas as pd

from src.backend.data import data_loader, preprocessor, splitter, windowing
from src.backend.sdk.prepared_data import PreparedData
from src.backend.utils.constants import (
    FEATURES_COUNT,
    PORTFOLIO_FEATURE_NAMES,
    WINDOW_SIZE,
)
from src.backend.utils.exceptions import ShapeMismatch
from src.backend.utils.logger import get_logger

_log = get_logger("dqn.pipeline")


def prepare(ticker: str, start: str, end: str, interval: str, known: list[str]) -> PreparedData:
    """Run the full data pipeline and return a :class:`PreparedData`.

    Args:
        ticker: Already-uppercased ticker symbol.
        start: ISO start date.
        end: ISO end date.
        interval: Bar interval (``'1d'``).
        known: List of suggested tickers used to compute ``is_suggested``.

    Returns:
        Populated :class:`PreparedData`.

    Raises:
        ShapeMismatch: If produced windows don't match ``(*, 30, 10)``.
        DataUnavailable: If the data fetch chain fails entirely.
    """
    ohlcv = data_loader.fetch(ticker, start, end, interval=interval)
    feats = preprocessor.compute_indicators(ohlcv)
    train_feats, test_feats, idx = splitter.split(feats)
    scaler = preprocessor.fit_scaler(train_feats)
    train_scaled = preprocessor.apply_scaler(train_feats, scaler)
    test_scaled = preprocessor.apply_scaler(test_feats, scaler)
    all_scaled = pd.concat([train_scaled, test_scaled], axis=0)
    for c in PORTFOLIO_FEATURE_NAMES:
        train_scaled[c] = 0.0
        test_scaled[c] = 0.0
        all_scaled[c] = 0.0
    train_w = windowing.make_windows(train_scaled)
    test_w = windowing.make_windows(test_scaled)
    if train_w.size > 0 and (train_w.shape[1:] != (WINDOW_SIZE, FEATURES_COUNT)):
        raise ShapeMismatch(f"train window shape {train_w.shape} != (*,30,10)")
    if test_w.size > 0 and (test_w.shape[1:] != (WINDOW_SIZE, FEATURES_COUNT)):
        raise ShapeMismatch(f"test window shape {test_w.shape} != (*,30,10)")
    prepared = PreparedData(
        ticker=ticker,
        start=start,
        end=end,
        is_suggested=ticker in known,
        ohlcv=ohlcv,
        features=all_scaled,
        train_windows=train_w,
        test_windows=test_w,
        train_df=train_scaled,
        test_df=test_scaled,
        scaler=scaler,
        split_train_end=idx.train_end,
        meta={"unscaled": feats},
    )
    _log.info(
        "pipeline %s %s..%s -> train=%s test=%s",
        ticker, start, end, train_w.shape, test_w.shape,
    )
    return prepared
