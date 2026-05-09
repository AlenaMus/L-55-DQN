"""Custom exception hierarchy for the trading SDK.

Every exception raised by the backend should subclass ``SDKError`` so callers
can use a single ``except`` clause when desired.
"""
from __future__ import annotations


class SDKError(Exception):
    """Base class for all backend-raised errors."""


class CudaUnavailable(SDKError):
    """Raised when ``torch.cuda.is_available()`` is False.

    The SDK refuses to construct, train, backtest, or infer on CPU. This is
    a binding rule from CLAUDE.md §6.1 — there is no CPU fallback path.
    """


class DataUnavailable(SDKError):
    """Raised when all three fetch tiers (parquet/yfinance/CSV) fail.

    Carries the ticker and date range in the message so the UI can surface
    a clear user-facing diagnostic.
    """


class RateLimitExceeded(SDKError):
    """Raised by ``ApiGatekeeper`` when a yfinance call would exceed limits.

    Only raised after retries with exponential back-off are exhausted; never
    for the first denied request.
    """


class CheckpointNotFound(SDKError):
    """Raised when ``predict_next`` or ``backtest`` are called before train."""


class ShapeMismatch(SDKError):
    """Raised at the SDK boundary when window/feature shapes disagree."""


class ConfigError(SDKError):
    """Raised when ``setup.json`` or ``rate_limits.json`` is malformed."""
