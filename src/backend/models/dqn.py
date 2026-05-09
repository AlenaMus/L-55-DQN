"""Baseline single-head DQN (PRD 2 §2.3, educational comparison only).

Shipped strictly for side-by-side learning vs. :class:`DuelingDQN`. The SDK
wires the Dueling variant for training, backtest, and inference.
"""
from __future__ import annotations

from torch import Tensor, nn

from src.backend.models.nn_blocks import Conv1DTrunk, init_weights, make_head
from src.backend.utils.constants import NUM_ACTIONS


class DQN(nn.Module):
    """Vanilla DQN: shared Conv1D trunk + a single Q-head over actions."""

    def __init__(self, head_hidden: int = 128, num_actions: int = NUM_ACTIONS) -> None:
        """Construct the trunk and Q-head.

        Args:
            head_hidden: Hidden width inside the Q-head.
            num_actions: Output dimensionality (3 for BUY/SELL/HOLD).
        """
        super().__init__()
        self.trunk = Conv1DTrunk()
        self.q_head = make_head(self.trunk.out_features, head_hidden, num_actions)
        self.apply(init_weights)

    def forward(self, x: Tensor) -> Tensor:
        """Compute Q-values for a batch of observations.

        Args:
            x: Tensor of shape ``(B, 30, 10)``.

        Returns:
            Tensor of shape ``(B, num_actions)`` of Q-values.
        """
        feats = self.trunk(x)
        return self.q_head(feats)  # type: ignore[no-any-return]
