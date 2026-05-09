"""Top-level pytest config: register the ``gpu`` marker and ensure ``src`` is on path.

GPU-dependent tests are tagged ``@pytest.mark.gpu`` so they can be skipped
with ``-m "not gpu"`` on machines without CUDA. The marker is registered here
because we are not authorized to modify ``pytest.ini``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``gpu`` marker so pytest does not warn about it.

    Args:
        config: The pytest config object.
    """
    config.addinivalue_line(
        "markers",
        "gpu: tests that require a CUDA-capable GPU; skipped automatically if absent",
    )


@pytest.fixture(autouse=True)
def _skip_gpu_when_unavailable(request: pytest.FixtureRequest) -> None:
    """Auto-skip ``@pytest.mark.gpu`` tests when CUDA is not available.

    Args:
        request: pytest fixture request.
    """
    if request.node.get_closest_marker("gpu") is not None:
        try:
            import torch
        except Exception:
            pytest.skip("torch not importable")
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
