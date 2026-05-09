"""Reduced-budget experiment runner for PRD-4 (cost / gamma / ticker sweeps).

Run with:

    python -m src.backend.experiments.runner cost-sweep --episodes 30
    python -m src.backend.experiments.runner gamma-sweep --episodes 30
    python -m src.backend.experiments.runner ticker-sweep --episodes 30

Deviations from PRD-4 spec are documented in ``docs/results/SUMMARY.md``:
reduced episode count, partial cost/gamma grids, and only the cached
tickers (AAPL / GOOGL).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.backend.experiments.reproducibility import set_seed
from src.backend.experiments.run_record import ExperimentRun, append_row
from src.backend.sdk.trading_sdk import TradingSDK
from src.backend.training import checkpoint as ckpt
from src.backend.utils import config_loader
from src.backend.utils.logger import get_logger
from src.backend.utils.paths import checkpoint_path, meta_path, repo_root

_log = get_logger("dqn.experiments")

# Reduced grids (see SUMMARY.md for rationale).
COST_GRID_BPS: list[float] = [0.0, 5.0, 25.0]   # {0%, 0.05% baseline, 0.25%}
GAMMA_GRID: list[float] = [0.90, 0.99, 0.995]
TICKER_GRID: list[tuple[str, str, str]] = [
    ("AAPL", "2020-01-01", "2024-01-01"),
    ("GOOGL", "2020-11-01", "2025-05-29"),
]
DEFAULT_TICKER = ("AAPL", "2020-01-01", "2024-01-01")
DEFAULT_SEED = 42


def _fmt_value(experiment: str, value: float | str) -> str:
    """Build a filesystem-safe directory name from a swept value."""
    if experiment == "cost":
        return f"{float(value):.0f}bps"
    if experiment == "gamma":
        return f"g{float(value):.3f}".replace(".", "p")
    return str(value)


def _override_config(sdk: TradingSDK, *, transaction_cost_bps: float | None, gamma: float | None) -> None:
    """Mutate both the cached ``setup.json`` and the SDK's per-instance copy.

    The SDK snapshots ``env`` and ``training`` at construction (see
    :class:`TradingSDK.__init__`), so a cache-only mutation will not reach
    :func:`build_env`. We patch both layers to keep them in sync.
    """
    cfg = config_loader.load_setup()
    if transaction_cost_bps is not None:
        cfg["env"]["transaction_cost_bps"] = float(transaction_cost_bps)
        sdk.cfg["env"]["transaction_cost_bps"] = float(transaction_cost_bps)
    if gamma is not None:
        cfg["training"]["gamma"] = float(gamma)
        sdk.cfg["training"]["gamma"] = float(gamma)


def _purge_checkpoint(ticker: str, start: str, end: str) -> None:
    """Force a fresh train by deleting any cached checkpoint + meta."""
    pt, mj = checkpoint_path(ticker, start, end), meta_path(ticker, start, end)
    for p in (pt, mj):
        if p.exists():
            p.unlink()


def _peak_vram_mb() -> float:
    """Return peak CUDA bytes since last reset, in MiB."""
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / 1024 / 1024)
    return 0.0


def _run_one_cell(
    *,
    sdk: TradingSDK,
    experiment: str,
    value: float | str,
    ticker: str,
    start: str,
    end: str,
    episodes: int,
    transaction_cost_bps: float,
    gamma: float,
    out_root: Path,
    runs_csv: Path,
) -> ExperimentRun:
    """Execute one prepare -> train -> backtest cycle and persist artifacts."""
    cell_dir = out_root / experiment / _fmt_value(experiment, value)
    cell_dir.mkdir(parents=True, exist_ok=True)
    ts_now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run = ExperimentRun(
        experiment=experiment, value=str(value), ticker=ticker, start=start, end=end,
        seed=DEFAULT_SEED, episodes=int(episodes),
        transaction_cost_bps=float(transaction_cost_bps), gamma=float(gamma),
        timestamp_utc=ts_now,
    )
    try:
        _override_config(sdk, transaction_cost_bps=transaction_cost_bps, gamma=gamma)
        set_seed(DEFAULT_SEED)
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        sdk.invalidate(ticker, start, end)
        _purge_checkpoint(ticker, start, end)
        sdk.prepare_data(ticker, start, end)
        t0 = time.time()
        meta = sdk.train(ticker, start, end, force_retrain=True, episodes=episodes)
        run.wall_clock_train_s = time.time() - t0
        run.best_train_return = float(meta.get("best_episode_return", float("nan")))
        t1 = time.time()
        bt = sdk.backtest(ticker, start, end)
        run.wall_clock_backtest_s = time.time() - t1
        run.peak_vram_mb = _peak_vram_mb()
        run.total_return = float(bt.metrics.total_return)
        run.sharpe = float(bt.metrics.sharpe)
        run.max_drawdown = float(bt.metrics.max_drawdown)
        run.win_rate = float(bt.metrics.win_rate)
        run.n_trades = int(bt.n_trades)
        run.n_wins = int(bt.n_wins)
        # Save artifacts.
        np.savetxt(cell_dir / "equity_curve.csv", bt.equity_curve, delimiter=",", header="equity", comments="")
        np.savetxt(cell_dir / "actions.csv", bt.actions, fmt="%d", delimiter=",", header="action", comments="")
        with (cell_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump({
                "experiment": experiment, "value": str(value),
                "ticker": ticker, "start": start, "end": end,
                "seed": DEFAULT_SEED, "episodes": episodes,
                "transaction_cost_bps": transaction_cost_bps, "gamma": gamma,
                "metrics": {
                    "total_return": run.total_return, "sharpe": run.sharpe,
                    "max_drawdown": run.max_drawdown, "win_rate": run.win_rate,
                    "n_trades": run.n_trades, "n_wins": run.n_wins,
                },
                "wall_clock_train_s": run.wall_clock_train_s,
                "wall_clock_backtest_s": run.wall_clock_backtest_s,
                "peak_vram_mb": run.peak_vram_mb,
                "timestamp_utc": ts_now,
            }, f, indent=2)
        _log.info("[%s=%s] OK return=%.4f sharpe=%.3f trades=%d", experiment, value,
                  run.total_return, run.sharpe, run.n_trades)
    except Exception as exc:  # noqa: BLE001 - record any failure and continue
        run.status = "failed"
        run.error = f"{type(exc).__name__}: {exc}"
        _log.error("[%s=%s] FAILED: %s\n%s", experiment, value, exc, traceback.format_exc())
    append_row(runs_csv, run)
    return run


def cost_sweep(sdk: TradingSDK, episodes: int, out_root: Path, runs_csv: Path) -> list[ExperimentRun]:
    """Run the transaction-cost sweep on the default ticker."""
    ticker, start, end = DEFAULT_TICKER
    return [
        _run_one_cell(sdk=sdk, experiment="cost", value=v, ticker=ticker, start=start, end=end,
                      episodes=episodes, transaction_cost_bps=v, gamma=0.99,
                      out_root=out_root, runs_csv=runs_csv)
        for v in COST_GRID_BPS
    ]


def gamma_sweep(sdk: TradingSDK, episodes: int, out_root: Path, runs_csv: Path) -> list[ExperimentRun]:
    """Run the discount-factor sweep on the default ticker."""
    ticker, start, end = DEFAULT_TICKER
    return [
        _run_one_cell(sdk=sdk, experiment="gamma", value=g, ticker=ticker, start=start, end=end,
                      episodes=episodes, transaction_cost_bps=5.0, gamma=g,
                      out_root=out_root, runs_csv=runs_csv)
        for g in GAMMA_GRID
    ]


def ticker_sweep(sdk: TradingSDK, episodes: int, out_root: Path, runs_csv: Path) -> list[ExperimentRun]:
    """Run the ticker sweep across cached parquets."""
    return [
        _run_one_cell(sdk=sdk, experiment="ticker", value=t, ticker=t, start=s, end=e,
                      episodes=episodes, transaction_cost_bps=5.0, gamma=0.99,
                      out_root=out_root, runs_csv=runs_csv)
        for (t, s, e) in TICKER_GRID
    ]


def _main(argv: list[str] | None = None) -> int:
    """CLI entry point for the three reduced sweeps."""
    parser = argparse.ArgumentParser(description="PRD-4 reduced experiment sweeps")
    parser.add_argument("command", choices=["cost-sweep", "gamma-sweep", "ticker-sweep", "all"])
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--out", type=str, default=str(repo_root() / "experiments"))
    args = parser.parse_args(argv)
    out_root = Path(args.out)
    runs_csv = out_root / "runs.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    sdk = TradingSDK()
    if args.command in ("cost-sweep", "all"):
        cost_sweep(sdk, args.episodes, out_root, runs_csv)
    if args.command in ("gamma-sweep", "all"):
        gamma_sweep(sdk, args.episodes, out_root, runs_csv)
    if args.command in ("ticker-sweep", "all"):
        ticker_sweep(sdk, args.episodes, out_root, runs_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
