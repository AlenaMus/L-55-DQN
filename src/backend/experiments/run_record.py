"""Subset of PRD-4 ``ExperimentRun`` schema used by the reduced runner.

We persist only the fields needed for the three reduced sweeps; full
PRD-4 schema (predict_action, predict_vscore, etc.) is left for a
follow-up. Existing columns must remain stable per AC-11.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CSV_FIELDS: list[str] = [
    "experiment", "value", "ticker", "start", "end", "seed", "episodes",
    "transaction_cost_bps", "gamma",
    "total_return", "sharpe", "max_drawdown", "win_rate",
    "n_trades", "n_wins", "best_train_return",
    "wall_clock_train_s", "wall_clock_backtest_s", "peak_vram_mb",
    "status", "error", "timestamp_utc",
]


@dataclass
class ExperimentRun:
    """Result row for a single grid cell (success or failure)."""

    experiment: str
    value: str
    ticker: str
    start: str
    end: str
    seed: int
    episodes: int
    transaction_cost_bps: float
    gamma: float
    total_return: float = float("nan")
    sharpe: float = float("nan")
    max_drawdown: float = float("nan")
    win_rate: float = float("nan")
    n_trades: int = 0
    n_wins: int = 0
    best_train_return: float = float("nan")
    wall_clock_train_s: float = 0.0
    wall_clock_backtest_s: float = 0.0
    peak_vram_mb: float = 0.0
    status: str = "ok"
    error: str = ""
    timestamp_utc: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    def to_csv_row(self) -> dict[str, Any]:
        """Project the dataclass onto the canonical CSV column order."""
        d = asdict(self)
        return {k: d.get(k, "") for k in CSV_FIELDS}


def append_row(csv_path: Path, run: ExperimentRun) -> None:
    """Append one row to ``runs.csv``, writing a header if the file is new."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(run.to_csv_row())
