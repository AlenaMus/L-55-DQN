"""Splitter tests: chronological 80/20."""
from __future__ import annotations

import pandas as pd
import pytest

from src.backend.data.splitter import split


def test_chronological_default_ratio() -> None:
    """Default 80/20 split puts first 80 rows in train, next 20 in test."""
    df = pd.DataFrame({"x": range(100)})
    train, test, idx = split(df, train_ratio=0.8)
    assert len(train) == 80
    assert len(test) == 20
    assert idx.train_end == 80
    # Chronological: train values strictly precede test values.
    assert train["x"].iloc[-1] < test["x"].iloc[0]


def test_invalid_ratio_raises() -> None:
    """Ratios outside (0, 1) raise ``ValueError``."""
    df = pd.DataFrame({"x": range(10)})
    with pytest.raises(ValueError):
        split(df, train_ratio=0.0)
    with pytest.raises(ValueError):
        split(df, train_ratio=1.0)


def test_too_few_rows_raises() -> None:
    """Splitter rejects DataFrames with fewer than 2 rows."""
    df = pd.DataFrame({"x": [42]})
    with pytest.raises(ValueError):
        split(df, train_ratio=0.5)
