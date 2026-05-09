"""Preprocessor tests: train-only scaler fit + warmup drop."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backend.data import preprocessor
from src.backend.data.preprocessor import compute_indicators, fit_scaler
from src.backend.utils.constants import BASE_FEATURE_NAMES


def _ohlcv(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Generate synthetic OHLCV.

    Args:
        n: Rows.
        seed: RNG seed.

    Returns:
        DataFrame with the standard 5 columns.
    """
    rng = np.random.default_rng(seed)
    closes = 100 + np.cumsum(rng.normal(0, 1, n))
    df = pd.DataFrame({
        "Open": closes + rng.normal(0, 0.5, n),
        "High": closes + np.abs(rng.normal(0, 1, n)),
        "Low": closes - np.abs(rng.normal(0, 1, n)),
        "Close": closes,
        "Volume": rng.integers(1_000, 10_000, n).astype(float),
    }, index=pd.date_range("2020-01-01", periods=n, freq="D"))
    df.index.name = "Date"
    return df


def test_indicators_no_nans_after_warmup() -> None:
    """All 8 base features are non-NaN after warm-up drop."""
    df = _ohlcv(200)
    out = compute_indicators(df)
    for c in BASE_FEATURE_NAMES:
        assert c in out.columns
        assert out[c].notna().all(), f"NaNs leaked in {c}"


def test_scaler_fit_train_only() -> None:
    """Test-split feature stats are not used to fit the scaler."""
    df = _ohlcv(300)
    feats = compute_indicators(df)
    train = feats.iloc[: 200]
    test = feats.iloc[200:]
    scaler = fit_scaler(train)
    # The scaler's data_min/data_max must equal train's min/max exactly.
    train_arr = train[list(BASE_FEATURE_NAMES)].to_numpy()
    np.testing.assert_allclose(scaler.scaler.data_min_, train_arr.min(axis=0), rtol=1e-10)
    np.testing.assert_allclose(scaler.scaler.data_max_, train_arr.max(axis=0), rtol=1e-10)
    # Now confirm the test split's extremes are *outside* the train min/max
    # in at least one column (otherwise the test is vacuous).
    test_arr = test[list(BASE_FEATURE_NAMES)].to_numpy()
    diff = (test_arr.min(axis=0) < train_arr.min(axis=0)).any() or (
        test_arr.max(axis=0) > train_arr.max(axis=0)
    ).any()
    assert diff, "test split lies inside train range; this dataset is too easy to detect leakage"


def test_apply_scaler_within_unit_range_on_train() -> None:
    """Train rows scale to [0, 1] (sanity); test rows may exceed."""
    df = _ohlcv(300)
    feats = compute_indicators(df)
    train, test = feats.iloc[: 200], feats.iloc[200:]
    scaler = fit_scaler(train)
    train_s = preprocessor.apply_scaler(train, scaler)
    arr = train_s[list(BASE_FEATURE_NAMES)].to_numpy()
    assert arr.min() >= -1e-9 and arr.max() <= 1 + 1e-9
    # Just exercise the test-split path (no assertion on value range).
    _ = preprocessor.apply_scaler(test, scaler)
