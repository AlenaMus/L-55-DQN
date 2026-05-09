"""GPU/CUDA helpers.

The whole project assumes ``cuda:0``. This module centralizes the assertion
and exposes a single ``cuda_device()`` accessor so other modules don't sprinkle
``torch.device("cuda:0")`` literals everywhere.
"""
from __future__ import annotations

import torch

from src.backend.utils.exceptions import CudaUnavailable
from src.backend.utils.logger import get_logger

_log = get_logger("dqn.device")
_FLAGS_APPLIED = False


def assert_cuda() -> None:
    """Assert that a CUDA-capable GPU is available.

    Raises:
        CudaUnavailable: If ``torch.cuda.is_available()`` returns False.
    """
    if not torch.cuda.is_available():
        raise CudaUnavailable(
            "CUDA is required for this SDK. torch.cuda.is_available() is False. "
            "See CLAUDE.md §6.1 — there is no CPU fallback path."
        )


def cuda_device() -> torch.device:
    """Return the canonical device handle (``cuda:0``).

    Returns:
        ``torch.device('cuda:0')``.

    Raises:
        CudaUnavailable: If no GPU is available.
    """
    assert_cuda()
    return torch.device("cuda:0")


def apply_cuda_flags() -> None:
    """Apply Blackwell-friendly CUDA flags exactly once.

    Sets ``cudnn.benchmark = True``, ``set_float32_matmul_precision('high')``
    (TF32 enabled for FP32 matmul) per CLAUDE.md §6.1.

    Subsequent calls are no-ops.
    """
    global _FLAGS_APPLIED
    if _FLAGS_APPLIED:
        return
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        _log.info(
            "CUDA flags applied: cudnn.benchmark=True, matmul_precision=high"
        )
    _FLAGS_APPLIED = True


def amp_dtype_from_str(name: str) -> torch.dtype:
    """Translate the ``setup.json`` AMP string into a ``torch.dtype``.

    Args:
        name: ``'bf16'`` (preferred on Blackwell) or ``'fp16'``.

    Returns:
        ``torch.bfloat16`` or ``torch.float16``.

    Raises:
        ValueError: For unknown names.
    """
    name_lc = name.lower()
    if name_lc in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name_lc in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"Unknown amp_dtype '{name}', expected 'bf16' or 'fp16'.")


def gpu_name() -> str:
    """Return the human-readable name of GPU 0.

    Returns:
        Empty string if no GPU is available, otherwise e.g. ``'NVIDIA GeForce RTX 5080'``.
    """
    if not torch.cuda.is_available():
        return ""
    return torch.cuda.get_device_name(0)
