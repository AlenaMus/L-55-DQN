"""Replay-buffer tests (FIFO, sampling shape, capacity overflow)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.backend.training.replay_buffer import ReplayBuffer
from src.backend.utils.constants import FEATURES_COUNT, WINDOW_SIZE


def _state() -> torch.Tensor:
    """Return a random ``(WINDOW_SIZE, FEATURES_COUNT)`` tensor.

    Returns:
        Random float32 tensor.
    """
    return torch.from_numpy(np.random.randn(WINDOW_SIZE, FEATURES_COUNT).astype(np.float32))


@pytest.mark.gpu
def test_buffer_fifo_overflow() -> None:
    """Pushing past capacity overwrites oldest entries (FIFO ring)."""
    cap = 5
    buf = ReplayBuffer(capacity=cap)
    # Push capacity+3 transitions
    for i in range(cap + 3):
        buf.push(_state(), action=i % 3, reward=float(i), next_state=_state(), done=(i % 2 == 0))
    assert len(buf) == cap
    # Position should have wrapped: 8 pushes mod 5 == 3.
    assert buf.position == 3


@pytest.mark.gpu
def test_buffer_sample_shapes_and_device() -> None:
    """Sampling returns float32 tensors on cuda with correct shapes."""
    buf = ReplayBuffer(capacity=64)
    for _ in range(64):
        buf.push(_state(), 0, 0.1, _state(), False)
    s, a, r, ns, d = buf.sample(16)
    assert s.shape == (16, WINDOW_SIZE, FEATURES_COUNT)
    assert ns.shape == (16, WINDOW_SIZE, FEATURES_COUNT)
    assert a.shape == (16,)
    assert r.shape == (16,)
    assert d.shape == (16,)
    assert s.device.type == "cuda"
    assert s.dtype == torch.float32
    assert a.dtype == torch.int64


@pytest.mark.gpu
def test_buffer_sample_too_large_raises() -> None:
    """``sample(B)`` with B > size raises ``ValueError``."""
    buf = ReplayBuffer(capacity=10)
    buf.push(_state(), 0, 0.0, _state(), False)
    with pytest.raises(ValueError):
        buf.sample(2)
