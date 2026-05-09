"""Vscore — max-Q normalized to [0, 100] using running stats (PRD 2 §2.6).

The running min/max of the Q-vector's max value are populated during the
most recent backtest and persisted in the meta JSON. At inference time we
normalize ``maxQ`` against those stats and clamp to ``[0, 100]``.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.backend.utils.constants import VSCORE_MAX, VSCORE_MIN


@dataclass
class VscoreStats:
    """Running min/max of max-Q across the last backtest."""

    q_max_min: float
    q_max_max: float

    def is_degenerate(self) -> bool:
        """True iff min == max (no spread to normalize against).

        Returns:
            ``True`` when the stats span zero range.
        """
        return abs(self.q_max_max - self.q_max_min) < 1e-9


def compute(q_vector_max: float, stats: VscoreStats) -> float:
    """Map ``q_vector_max`` into ``[0, 100]`` using ``stats``.

    Args:
        q_vector_max: ``Q.max()`` evaluated on the current observation.
        stats: Running stats from the most recent backtest.

    Returns:
        Vscore in ``[0, 100]``. Returns 50.0 when stats are degenerate.
    """
    if stats.is_degenerate():
        return 50.0
    span = stats.q_max_max - stats.q_max_min
    raw = (q_vector_max - stats.q_max_min) / span * VSCORE_MAX
    if raw < VSCORE_MIN:
        return VSCORE_MIN
    if raw > VSCORE_MAX:
        return VSCORE_MAX
    return float(raw)
