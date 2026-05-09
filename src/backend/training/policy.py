"""ε-greedy action selection helper (split from ``trainer.py``)."""
from __future__ import annotations

import random

import torch
from torch import nn

from src.backend.utils._typing import FloatArr
from src.backend.utils.constants import NUM_ACTIONS


def select_action(
    model: nn.Module,
    obs: FloatArr,
    epsilon: float,
    device: torch.device,
    amp: torch.dtype,
) -> int:
    """Pick an action via ε-greedy over current Q-values.

    Args:
        model: Online Q-network.
        obs: Observation array of shape ``(30, 10)``.
        epsilon: Exploration rate in ``[0, 1]``.
        device: Torch device on which the model lives.
        amp: AMP dtype to use during the forward pass (bf16 or fp16).

    Returns:
        Integer action id in ``{0, 1, 2}``.
    """
    if random.random() < epsilon:
        return random.randrange(NUM_ACTIONS)
    x = torch.from_numpy(obs).to(device).unsqueeze(0)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=amp):  # type: ignore[attr-defined]
        q = model(x)
    return int(q.argmax(dim=-1).item())


def greedy_action(
    model: nn.Module,
    obs: FloatArr,
    device: torch.device,
    amp: torch.dtype,
) -> tuple[int, FloatArr]:
    """Pick the argmax action; also return the Q-vector (for telemetry).

    Args:
        model: Online Q-network.
        obs: Observation of shape ``(30, 10)``.
        device: Torch device.
        amp: AMP dtype.

    Returns:
        Tuple ``(action_id, q_vector)`` where ``q_vector`` has shape ``(3,)``
        as a float32 numpy array.
    """
    x = torch.from_numpy(obs).to(device).unsqueeze(0)
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=amp):  # type: ignore[attr-defined]
        q = model(x)
    qv: FloatArr = q.detach().to(torch.float32).cpu().numpy().reshape(-1)
    return int(qv.argmax()), qv
