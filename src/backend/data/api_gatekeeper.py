"""Token-bucket rate limiter for yfinance calls (PRD 1 §2.4).

All ``yfinance.download(...)`` invocations MUST be wrapped via the ``@gated``
decorator exposed here. The gatekeeper enforces four limits read from
``config/rate_limits.json``:

* ``requests_per_minute`` — sliding-window cap.
* ``requests_per_hour``   — sliding-window cap.
* ``max_concurrent``      — semaphore.
* ``burst``               — N requests within W seconds.

After ``retries.max_attempts`` retries with exponential back-off, raises
:class:`RateLimitExceeded`.
"""
from __future__ import annotations

import functools
import threading
import time
from collections import deque
from typing import Any, Callable, TypeVar

from src.backend.utils.config_loader import load_rate_limits
from src.backend.utils.exceptions import RateLimitExceeded
from src.backend.utils.logger import get_logger

_log = get_logger("dqn.gatekeeper")
F = TypeVar("F", bound=Callable[..., Any])


class ApiGatekeeper:
    """Sliding-window + token-bucket gate for yfinance traffic."""

    _SINGLETON: "ApiGatekeeper | None" = None

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Construct a gatekeeper from ``rate_limits.json``.

        Args:
            config: Optional pre-loaded rate-limit dict; ``None`` reads the
                file via :func:`load_rate_limits`.
        """
        cfg = (config if config is not None else load_rate_limits())["yfinance"]
        self.rpm: int = int(cfg["requests_per_minute"])
        self.rph: int = int(cfg["requests_per_hour"])
        self.max_concurrent: int = int(cfg["max_concurrent"])
        self.burst_n: int = int(cfg["burst"]["max_requests"])
        self.burst_w: float = float(cfg["burst"]["window_seconds"])
        self.max_attempts: int = int(cfg["retries"]["max_attempts"])
        self.backoff: list[float] = [float(x) for x in cfg["retries"]["backoff_seconds"]]
        self._lock = threading.Lock()
        self._sem = threading.BoundedSemaphore(self.max_concurrent)
        self._minute: deque[float] = deque()
        self._hour: deque[float] = deque()
        self._burst: deque[float] = deque()

    @classmethod
    def instance(cls) -> "ApiGatekeeper":
        """Return the process-wide gatekeeper singleton.

        Returns:
            A shared ``ApiGatekeeper``, constructed lazily.
        """
        if cls._SINGLETON is None:
            cls._SINGLETON = cls()
        return cls._SINGLETON

    def _wait_for_slot(self) -> None:
        """Block until all sliding-window limits permit a new request.

        Returns:
            None. On return the caller may make exactly one request.
        """
        while True:
            with self._lock:
                now = time.monotonic()
                self._evict(self._minute, now, 60.0)
                self._evict(self._hour, now, 3600.0)
                self._evict(self._burst, now, self.burst_w)
                if (
                    len(self._minute) < self.rpm
                    and len(self._hour) < self.rph
                    and len(self._burst) < self.burst_n
                ):
                    self._minute.append(now)
                    self._hour.append(now)
                    self._burst.append(now)
                    return
                wait = self._next_wait(now)
            time.sleep(max(wait, 0.01))

    @staticmethod
    def _evict(q: deque[float], now: float, window: float) -> None:
        """Drop timestamps older than ``window`` seconds from ``q``.

        Args:
            q: Deque of monotonic timestamps.
            now: Current monotonic time.
            window: Window length in seconds.
        """
        while q and now - q[0] > window:
            q.popleft()

    def _next_wait(self, now: float) -> float:
        """Compute the smallest sleep that frees up at least one limit.

        Args:
            now: Current monotonic time.

        Returns:
            Seconds until the earliest window expires.
        """
        waits: list[float] = []
        if len(self._minute) >= self.rpm:
            waits.append(60.0 - (now - self._minute[0]))
        if len(self._hour) >= self.rph:
            waits.append(3600.0 - (now - self._hour[0]))
        if len(self._burst) >= self.burst_n:
            waits.append(self.burst_w - (now - self._burst[0]))
        return min(waits) if waits else 0.0

    def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Invoke ``fn`` under the gate with retries and back-off.

        Args:
            fn: The callable to invoke (typically ``yfinance.download``).
            *args: Positional args for ``fn``.
            **kwargs: Keyword args for ``fn``.

        Returns:
            Whatever ``fn`` returns.

        Raises:
            RateLimitExceeded: If all retries fail.
        """
        last_err: Exception | None = None
        for attempt in range(self.max_attempts):
            self._wait_for_slot()
            with self._sem:
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:  # pragma: no cover - network-dependent
                    last_err = exc
                    delay = self.backoff[min(attempt, len(self.backoff) - 1)]
                    _log.warning("yfinance call failed (attempt %d): %s", attempt + 1, exc)
                    time.sleep(delay)
        raise RateLimitExceeded(
            f"yfinance call failed after {self.max_attempts} attempts: {last_err}"
        )


def gated(fn: F) -> F:
    """Decorator routing ``fn`` through :class:`ApiGatekeeper`.

    Args:
        fn: Function whose calls should be rate-limited.

    Returns:
        Wrapped function with identical signature.
    """
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return ApiGatekeeper.instance().call(fn, *args, **kwargs)

    return wrapper  # type: ignore[return-value]
