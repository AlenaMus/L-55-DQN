"""Predictor end-to-end test on a tiny synthetic dataset.

Marked ``gpu`` because :class:`Predictor` asserts CUDA. The test trains for
a single episode and confirms the output Prediction has a valid shape and
field set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backend.inference.predictor import Prediction
from src.backend.utils.constants import ACTION_NAMES


@pytest.mark.gpu
def test_predict_next_returns_valid_prediction() -> None:
    """End-to-end: prepare -> 1-episode train -> backtest -> predict."""
    from src.backend.sdk.trading_sdk import TradingSDK

    sdk = TradingSDK()

    # Build a synthetic OHLCV frame and inject it into the data loader so the
    # fetch chain returns it without network access.
    n = 250
    rng = np.random.default_rng(0)
    closes = 100 + np.cumsum(rng.normal(0, 1, n))
    df = pd.DataFrame({
        "Open": closes + rng.normal(0, 0.5, n),
        "High": closes + np.abs(rng.normal(0, 1, n)),
        "Low": closes - np.abs(rng.normal(0, 1, n)),
        "Close": closes,
        "Volume": rng.integers(1_000, 10_000, n).astype(float),
    }, index=pd.date_range("2020-01-01", periods=n, freq="D"))
    df.index.name = "Date"

    import unittest.mock as um
    with um.patch("src.backend.data.data_loader.fetch", return_value=df):
        pred: Prediction = sdk.predict_next("FAKEX", "2020-01-01", "2021-01-01")  # short range OK

    assert pred.action in ACTION_NAMES
    assert 0.0 <= pred.vscore <= 100.0
    assert isinstance(pred.reasoning, str) and pred.reasoning != ""
    assert pred.future_prices.shape == (20,)
    assert pred.future_actions.shape == (20,)
    assert pred.q_vector.shape == (3,)
