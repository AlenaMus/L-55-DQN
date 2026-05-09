"""Trainer smoke test: 1 episode of training on a tiny env."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.mark.gpu
def test_trainer_runs_one_episode() -> None:
    """Trainer.fit completes for a single episode on synthetic data."""
    from src.backend.env.trading_env import TradingEnv
    from src.backend.training.trainer import Trainer
    from src.backend.utils.constants import FEATURES_COUNT, WINDOW_SIZE

    n_windows = 50
    windows = np.zeros((n_windows, WINDOW_SIZE, FEATURES_COUNT), dtype=np.float32)
    closes = 100 + np.arange(n_windows + 1, dtype=np.float64)
    ohlcv = pd.DataFrame({
        "Open": closes - 0.1,
        "High": closes + 1.0,
        "Low": closes - 1.0,
        "Close": closes,
        "Volume": np.full_like(closes, 1000.0),
    })
    env = TradingEnv(windows=windows, ohlcv_slice=ohlcv, transaction_cost_bps=5.0)
    trainer = Trainer(env, override={"episodes": 1, "cuda_batch_size": 8, "replay_capacity": 256})
    result = trainer.fit()
    assert result.episodes == 1
    assert result.train_seconds >= 0.0
