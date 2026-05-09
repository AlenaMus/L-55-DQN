"""Single-seed determinism helper for the experiment runner.

Determinism caveats from PRD-2 §2.4 still apply (cudnn.benchmark + AMP),
so identical seeds reproduce results only within the AC-8 tolerance band.
"""
from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python ``random``, NumPy, and Torch (CPU + CUDA).

    Args:
        seed: Integer seed; the same value is propagated to every RNG.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
