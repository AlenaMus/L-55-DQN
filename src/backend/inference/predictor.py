"""One-step inference: action + Vscore + reasoning + 20-bar future overlay (PRD 2 §2.6)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch

from src.backend.inference import future_overlay, reasoning, vscore
from src.backend.inference.vscore import VscoreStats
from src.backend.models.dueling_dqn import DuelingDQN
from src.backend.training import checkpoint as ckpt
from src.backend.training.policy import greedy_action
from src.backend.utils._typing import FloatArr, IntArr
from src.backend.utils.config_loader import get_section
from src.backend.utils.constants import ACTION_NAMES, FEATURES_COUNT, WINDOW_SIZE
from src.backend.utils.device import amp_dtype_from_str, assert_cuda


@dataclass
class Prediction:
    """Output of :meth:`Predictor.predict_next`."""

    action: str            # "BUY" | "SELL" | "HOLD"
    action_id: int
    vscore: float          # 0..100
    reasoning: str
    future_prices: FloatArr
    future_actions: IntArr
    q_vector: FloatArr
    note: str = "model belief, not forecast"


class Predictor:
    """Loads a checkpoint and produces a one-step :class:`Prediction`."""

    def __init__(self, ticker: str, start: str, end: str) -> None:
        """Load weights + meta for the cached ``(ticker, start, end)`` key.

        Args:
            ticker: Uppercase ticker.
            start: ISO start.
            end: ISO end.

        Raises:
            CheckpointNotFound: If no matching checkpoint exists.
            CudaUnavailable: If no CUDA GPU is available.
        """
        assert_cuda()
        self.ticker, self.start, self.end = ticker, start, end
        self.amp = amp_dtype_from_str(get_section("model").get("amp_dtype", "bf16"))
        self.device = torch.device("cuda:0")
        self.model = DuelingDQN(head_hidden=int(get_section("model").get("head_hidden", 128)))
        self.meta = ckpt.load(self.model, ticker, start, end, device=str(self.device))
        self.model.eval()
        vs = self.meta.get("vscore", {})
        self.vscore_stats = VscoreStats(
            q_max_min=float(vs.get("q_max_min", 0.0)),
            q_max_max=float(vs.get("q_max_max", 1.0)),
        )

    def predict_next(
        self,
        last_window: FloatArr,
        unscaled_features: pd.DataFrame,
        ohlcv: pd.DataFrame,
    ) -> Prediction:
        """Produce one BUY/SELL/HOLD decision plus the inference bundle.

        Args:
            last_window: Most recent ``(30, 10)`` observation, scaled.
            unscaled_features: DataFrame of *unscaled* indicator values used
                for the reasoning string.
            ohlcv: Aligned OHLCV DataFrame; used for volume z-score and the
                last close in the future overlay.

        Returns:
            Populated :class:`Prediction`.

        Raises:
            ValueError: On shape mismatch.
        """
        if last_window.shape != (WINDOW_SIZE, FEATURES_COUNT):
            raise ValueError(
                f"last_window must be ({WINDOW_SIZE},{FEATURES_COUNT}); got {last_window.shape}"
            )
        a, qv = greedy_action(self.model, last_window, self.device, self.amp)
        v_now = vscore.compute(float(qv.max()), self.vscore_stats)
        text = reasoning.build(unscaled_features, ohlcv)
        last_close = float(ohlcv["Close"].iloc[-1])
        prices, actions = future_overlay.project(
            self.model, last_window, last_close, seed=int(self.meta.get("seed", 0))
        )
        return Prediction(
            action=ACTION_NAMES[a],
            action_id=int(a),
            vscore=float(v_now),
            reasoning=text,
            future_prices=prices,
            future_actions=actions,
            q_vector=qv,
        )
