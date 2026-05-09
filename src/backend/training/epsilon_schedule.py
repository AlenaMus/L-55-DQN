"""Linear ε-greedy decay schedule (PRD 2 §2.4).

ε decays linearly from ``eps_start`` (default 1.0) to ``eps_end`` (default
0.05) over the first ``eps_decay_fraction`` of total episodes (default 50%);
afterwards ε stays at ``eps_end``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EpsilonSchedule:
    """Episode-indexed ε scheduler."""

    eps_start: float = 1.0
    eps_end: float = 0.05
    total_episodes: int = 200
    decay_fraction: float = 0.5

    def __post_init__(self) -> None:
        """Validate constructor args.

        Raises:
            ValueError: For out-of-range inputs.
        """
        if not 0.0 <= self.eps_end <= self.eps_start <= 1.0:
            raise ValueError(
                f"need 0 <= eps_end ({self.eps_end}) <= eps_start ({self.eps_start}) <= 1"
            )
        if self.total_episodes <= 0:
            raise ValueError(f"total_episodes must be > 0; got {self.total_episodes}")
        if not 0.0 < self.decay_fraction <= 1.0:
            raise ValueError(f"decay_fraction must be in (0, 1]; got {self.decay_fraction}")

    def value(self, episode: int) -> float:
        """Return ε for episode ``episode`` (0-indexed).

        Args:
            episode: Current episode index in ``[0, total_episodes-1]``.

        Returns:
            Linearly interpolated ε. Clamped to ``[eps_end, eps_start]``.
        """
        decay_end = max(1, int(self.total_episodes * self.decay_fraction))
        if episode <= 0:
            return self.eps_start
        if episode >= decay_end:
            return self.eps_end
        frac = episode / decay_end
        return self.eps_start + frac * (self.eps_end - self.eps_start)
