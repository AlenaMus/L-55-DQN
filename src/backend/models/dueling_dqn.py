"""Dueling DQN (Wang et al., 2016) — production network for this project.

Architecture (PRD 2 §2.3)::

    input  (B, 30, 10)
        -> Conv1DTrunk -> (B, 64)
        -> V-stream:  Linear(64, 128) -> ReLU -> Linear(128, 1)   -> V(s)
        -> A-stream:  Linear(64, 128) -> ReLU -> Linear(128, 3)   -> A(s, ·)
        -> combine:   Q = V + (A - mean_a A)
"""
from __future__ import annotations

from torch import Tensor, nn

from src.backend.models.nn_blocks import Conv1DTrunk, init_weights, make_head
from src.backend.utils.constants import NUM_ACTIONS


class DuelingDQN(nn.Module):
    """Dueling DQN with a shared Conv1D body and V/A heads."""

    def __init__(self, head_hidden: int = 128, num_actions: int = NUM_ACTIONS) -> None:
        """Construct trunk and the two streams.

        Args:
            head_hidden: Hidden width inside both V and A heads.
            num_actions: Output dim of the A-stream (3 for BUY/SELL/HOLD).
        """
        super().__init__()
        self.trunk = Conv1DTrunk()
        d = self.trunk.out_features
        self.value_head = make_head(d, head_hidden, 1)
        self.advantage_head = make_head(d, head_hidden, num_actions)
        self.num_actions = num_actions
        self.apply(init_weights)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass returning combined Q-values.

        Args:
            x: Observation tensor of shape ``(B, 30, 10)``.

        Returns:
            Tensor of shape ``(B, num_actions)``.
        """
        feats = self.trunk(x)
        v = self.value_head(feats)              # (B, 1)
        a = self.advantage_head(feats)          # (B, num_actions)
        return self._combine_streams(v, a)

    @staticmethod
    def _combine_streams(v: Tensor, a: Tensor) -> Tensor:
        """Dueling combine: ``Q = V + (A - mean_a A)`` (Wang et al., 2016).

        The mean-subtraction term forces the advantage stream to have zero
        mean across actions; without it ``V`` and ``A`` would be
        unidentifiable. See Wang, Schaul, Hessel, van Hasselt, Lanctot, de
        Freitas, "Dueling Network Architectures for Deep Reinforcement
        Learning", ICML 2016 (arXiv:1511.06581), eq. (9).

        Args:
            v: Value-stream output of shape ``(B, 1)``.
            a: Advantage-stream output of shape ``(B, num_actions)``.

        Returns:
            Combined Q-values of shape ``(B, num_actions)``.
        """
        return v + (a - a.mean(dim=-1, keepdim=True))

    def heads(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(V, A, Q)`` simultaneously (used by tests/visualizations).

        Args:
            x: Observation tensor of shape ``(B, 30, 10)``.

        Returns:
            Tuple ``(V[B,1], A[B,3], Q[B,3])``.
        """
        feats = self.trunk(x)
        v = self.value_head(feats)
        a = self.advantage_head(feats)
        q = self._combine_streams(v, a)
        return v, a, q
