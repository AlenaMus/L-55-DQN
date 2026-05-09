"""Uniform replay buffer with pinned-CPU staging (PRD 2 §2.4).

Transitions ``(state, action, reward, next_state, done)`` are stored on CPU
in ``float16`` to bound host memory; ``sample(batch)`` returns tensors
already moved to ``cuda`` with ``non_blocking=True`` from a pinned-memory
buffer for fast H2D transfer.
"""
from __future__ import annotations

import torch
from torch import Tensor

from src.backend.utils.constants import (
    DEFAULT_REPLAY_CAPACITY,
    FEATURES_COUNT,
    WINDOW_SIZE,
)


class ReplayBuffer:
    """FIFO uniform replay buffer."""

    def __init__(
        self,
        capacity: int = DEFAULT_REPLAY_CAPACITY,
        window_size: int = WINDOW_SIZE,
        features: int = FEATURES_COUNT,
        device: str = "cuda:0",
    ) -> None:
        """Pre-allocate pinned CPU storage for the whole buffer.

        Args:
            capacity: Maximum number of transitions retained.
            window_size: Time dim of state/next_state.
            features: Channel dim of state/next_state.
            device: Sample destination device.
        """
        self.capacity = int(capacity)
        self.device = torch.device(device)
        s_shape = (capacity, window_size, features)
        # Host-pinned float16 storage
        self.states = torch.zeros(s_shape, dtype=torch.float16, pin_memory=True)
        self.next_states = torch.zeros(s_shape, dtype=torch.float16, pin_memory=True)
        self.actions = torch.zeros(capacity, dtype=torch.int64, pin_memory=True)
        self.rewards = torch.zeros(capacity, dtype=torch.float16, pin_memory=True)
        self.dones = torch.zeros(capacity, dtype=torch.float16, pin_memory=True)
        self._pos = 0
        self._size = 0

    def __len__(self) -> int:
        """Current number of stored transitions.

        Returns:
            Integer count in ``[0, capacity]``.
        """
        return self._size

    def push(
        self,
        state: Tensor | "torch.Tensor",
        action: int,
        reward: float,
        next_state: Tensor,
        done: bool,
    ) -> None:
        """Append one transition (overwriting the oldest when at capacity).

        Args:
            state: Tensor of shape ``(W, F)``, any dtype/device.
            action: Discrete action id.
            reward: Scalar reward.
            next_state: Tensor of shape ``(W, F)``.
            done: Episode termination flag.
        """
        i = self._pos
        self.states[i] = state.detach().to(dtype=torch.float16, device="cpu")
        self.next_states[i] = next_state.detach().to(dtype=torch.float16, device="cpu")
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.dones[i] = 1.0 if done else 0.0
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Draw a uniform mini-batch and move it to GPU non-blocking.

        Args:
            batch_size: Number of transitions to draw.

        Returns:
            Tuple ``(states, actions, rewards, next_states, dones)``. States
            and rewards/dones are ``float32`` on ``cuda``; actions are
            ``int64`` on ``cuda``.

        Raises:
            ValueError: If ``batch_size`` exceeds current buffer size.
        """
        if batch_size > self._size:
            raise ValueError(f"batch_size {batch_size} > buffer size {self._size}")
        idx = torch.randint(low=0, high=self._size, size=(batch_size,))
        s = self.states[idx].to(self.device, dtype=torch.float32, non_blocking=True)
        ns = self.next_states[idx].to(self.device, dtype=torch.float32, non_blocking=True)
        a = self.actions[idx].to(self.device, non_blocking=True)
        r = self.rewards[idx].to(self.device, dtype=torch.float32, non_blocking=True)
        d = self.dones[idx].to(self.device, dtype=torch.float32, non_blocking=True)
        return s, a, r, ns, d

    @property
    def position(self) -> int:
        """Current write cursor (used by FIFO tests).

        Returns:
            Next index that ``push`` will write to.
        """
        return self._pos
