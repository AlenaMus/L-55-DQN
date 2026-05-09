"""Chronological train/test splitter (PRD 1 §2.8)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.backend.utils.config_loader import get_section


@dataclass
class SplitIndices:
    """Boundary indices for a chronological 80/20 (or configured) split."""

    train_end: int
    test_start: int
    n_total: int


def split(df: pd.DataFrame, train_ratio: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame, SplitIndices]:
    """Split ``df`` chronologically into train and test slices.

    Args:
        df: DataFrame to split. Splitting is on row index, no shuffling.
        train_ratio: Fraction of rows for training. ``None`` reads the value
            from ``setup.json["data"]["split"]["train"]``.

    Returns:
        Tuple ``(train_df, test_df, indices)``.

    Raises:
        ValueError: If ``df`` has fewer than 2 rows or the ratio is invalid.
    """
    if train_ratio is None:
        try:
            train_ratio = float(get_section("data")["split"]["train"])
        except KeyError as exc:
            raise ValueError("setup.json missing data.split.train") from exc
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0,1); got {train_ratio}")
    n = len(df)
    if n < 2:
        raise ValueError(f"Need at least 2 rows to split; got {n}")
    cut = max(1, int(n * train_ratio))
    train_df = df.iloc[:cut].copy()
    test_df = df.iloc[cut:].copy()
    return train_df, test_df, SplitIndices(train_end=cut, test_start=cut, n_total=n)
