"""ApiGatekeeper rate-limit tests (PRD 1 acceptance #4)."""
from __future__ import annotations

import time

from src.backend.data.api_gatekeeper import ApiGatekeeper, gated


def _tight_config() -> dict[str, dict]:
    """Return a config that forces sliding-window pressure.

    Returns:
        Dict mirroring ``rate_limits.json`` structure.
    """
    return {
        "yfinance": {
            "requests_per_minute": 5,
            "requests_per_hour": 1000,
            "max_concurrent": 4,
            "burst": {"max_requests": 1000, "window_seconds": 60},
            "retries": {"max_attempts": 1, "backoff_seconds": [0.0]},
            "raise_on_exhaustion": True,
        }
    }


def test_gatekeeper_throttles_minute_window() -> None:
    """The (rpm+1)th call inside one minute is delayed."""
    gk = ApiGatekeeper(config=_tight_config())
    calls: list[float] = []

    def fn() -> int:
        calls.append(time.monotonic())
        return 1

    # Fire 5 calls — they should all proceed without delay.
    t0 = time.monotonic()
    for _ in range(5):
        gk.call(fn)
    fast_elapsed = time.monotonic() - t0
    assert fast_elapsed < 1.0, "first 5 calls should not block"

    # The 6th call must be delayed until the oldest minute-window slot expires.
    # We don't actually wait 60s; instead we assert the gate's internal state.
    assert len(gk._minute) == 5  # noqa: SLF001  intentional white-box check
    expected_wait = gk._next_wait(time.monotonic())  # noqa: SLF001
    assert expected_wait > 0.0


def test_gated_decorator_routes_through_singleton() -> None:
    """Functions decorated with ``@gated`` use the process-wide singleton."""
    @gated
    def sample(n: int) -> int:
        """Trivial gated function used to exercise the decorator path."""
        return n + 1

    out = sample(41)
    assert out == 42
