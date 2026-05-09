"""Tests for the Dueling DQN combine identity (PRD 2 acceptance #1)."""
from __future__ import annotations

import pytest
import torch

from src.backend.models.dueling_dqn import DuelingDQN
from src.backend.utils.constants import FEATURES_COUNT, NUM_ACTIONS, WINDOW_SIZE


def test_combine_streams_identity() -> None:
    """``Q == V + (A - A.mean(dim=-1, keepdim=True))`` — exact identity."""
    v = torch.tensor([[1.5], [-2.0]])
    a = torch.tensor([[0.4, -0.1, 0.7], [1.2, 0.0, -0.5]])
    q = DuelingDQN._combine_streams(v, a)
    expected = v + (a - a.mean(dim=-1, keepdim=True))
    assert torch.allclose(q, expected)
    # Mean of the second term is zero across actions.
    centered = a - a.mean(dim=-1, keepdim=True)
    assert torch.allclose(centered.mean(dim=-1), torch.zeros(centered.shape[0]), atol=1e-6)


def test_forward_shape_cpu() -> None:
    """Forward returns ``(B, NUM_ACTIONS)`` on CPU as well as GPU."""
    model = DuelingDQN()
    x = torch.randn(4, WINDOW_SIZE, FEATURES_COUNT)
    y = model(x)
    assert y.shape == (4, NUM_ACTIONS)


def test_heads_returns_v_a_q() -> None:
    """``heads()`` returns ``(V, A, Q)`` and Q matches the combine."""
    model = DuelingDQN()
    x = torch.randn(2, WINDOW_SIZE, FEATURES_COUNT)
    v, a, q = model.heads(x)
    assert v.shape == (2, 1)
    assert a.shape == (2, NUM_ACTIONS)
    assert q.shape == (2, NUM_ACTIONS)
    assert torch.allclose(q, v + (a - a.mean(dim=-1, keepdim=True)))


@pytest.mark.gpu
def test_forward_runs_on_cuda() -> None:
    """The model runs forward on cuda:0 with the binding shape."""
    model = DuelingDQN().to("cuda:0")
    x = torch.randn(8, WINDOW_SIZE, FEATURES_COUNT, device="cuda:0")
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = model(x)
    assert y.shape == (8, NUM_ACTIONS)
