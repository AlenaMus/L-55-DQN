"""Shared Conv1D body for both DQN and Dueling DQN (PRD 2 §2.3).

Input is the windowed observation: ``(batch, 30, 10)``. We permute to
channels-first ``(batch, 10, 30)`` for ``nn.Conv1d``, run two Conv blocks of
two convolutions each (32 -> 32 -> 64 -> 64 channels), then global-average-
pool over the time axis to produce a ``(batch, 64)`` feature vector.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from src.backend.utils.constants import FEATURES_COUNT


class Conv1DTrunk(nn.Module):
    """Two-block Conv1D trunk producing a 64-d vector from a (B, 30, 10) window."""

    def __init__(
        self,
        in_features: int = FEATURES_COUNT,
        kernel_size: int = 3,
    ) -> None:
        """Build the trunk.

        Args:
            in_features: Number of feature channels per timestep (10).
            kernel_size: Convolution kernel size (3 with padding=1 keeps
                the time dimension fixed).
        """
        super().__init__()
        pad = kernel_size // 2
        self.block1 = nn.Sequential(
            nn.Conv1d(in_features, 32, kernel_size=kernel_size, padding=pad),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, kernel_size=kernel_size, padding=pad),
            nn.ReLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=kernel_size, padding=pad),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=kernel_size, padding=pad),
            nn.ReLU(inplace=True),
        )

    @property
    def out_features(self) -> int:
        """Output feature dimension after global-average-pool.

        Returns:
            ``64``, the channel count after block 2.
        """
        return 64

    def forward(self, x: Tensor) -> Tensor:
        """Run the trunk.

        Args:
            x: Tensor of shape ``(B, 30, 10)``.

        Returns:
            Tensor of shape ``(B, 64)``.
        """
        # (B, 30, 10) -> (B, 10, 30)
        h = x.transpose(1, 2)
        h = self.block1(h)
        h = self.block2(h)
        # global average pool over time axis
        h = h.mean(dim=-1)
        return h  # type: ignore[no-any-return]


def make_head(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    """Build a 2-layer ReLU MLP head: ``Linear -> ReLU -> Linear``.

    Args:
        in_dim: Input dim (typically 64 from the trunk).
        hidden: Hidden width (typically 128).
        out_dim: Output dim (1 for V-stream, 3 for A-stream / DQN head).

    Returns:
        ``nn.Sequential`` head module.
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(inplace=True),
        nn.Linear(hidden, out_dim),
    )


def init_weights(module: nn.Module) -> None:
    """Apply He-init to Conv1d/Linear; default-init for everything else.

    Args:
        module: A module to initialize. Pass to ``model.apply(init_weights)``.
    """
    if isinstance(module, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


__all__ = ["Conv1DTrunk", "make_head", "init_weights"]
# touch torch to silence unused-import warning when type-only.
_ = torch
