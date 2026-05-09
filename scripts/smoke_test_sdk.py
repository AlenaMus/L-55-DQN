"""End-to-end CLI smoke test of the TradingSDK.

Usage:

    python scripts/smoke_test_sdk.py AAPL 2015-01-01 2025-01-01
    python scripts/smoke_test_sdk.py AAPL 2015-01-01 2025-01-01 --episodes 3

Runs ``prepare_data -> train -> backtest -> predict_next`` in sequence and
prints a summary. Set ``--episodes`` low for a quick GPU sanity check.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make ``src`` importable when running this script directly.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.backend.sdk import TradingSDK  # noqa: E402
from src.backend.utils.device import gpu_name  # noqa: E402


def main(argv: list[str]) -> int:
    """Parse CLI args and run the full pipeline.

    Args:
        argv: Argument list (excluding the program name).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="DQN SDK smoke test")
    parser.add_argument("ticker", help="Ticker symbol, e.g. AAPL")
    parser.add_argument("start", help="ISO start date YYYY-MM-DD")
    parser.add_argument("end", help="ISO end date YYYY-MM-DD")
    parser.add_argument("--episodes", type=int, default=None, help="Override episode budget")
    parser.add_argument("--force-retrain", action="store_true", help="Bypass checkpoint cache")
    args = parser.parse_args(argv)

    sdk = TradingSDK()
    print(f"GPU: {gpu_name()}")
    t0 = time.time()
    prepared = sdk.prepare_data(args.ticker, args.start, args.end)
    print(
        f"prepare_data ok in {time.time() - t0:.2f}s "
        f"train={prepared.train_windows.shape} test={prepared.test_windows.shape}"
    )

    t0 = time.time()
    meta = sdk.train(args.ticker, args.start, args.end, force_retrain=args.force_retrain, episodes=args.episodes)
    print(f"train ok in {time.time() - t0:.2f}s; best_ret={meta.get('best_episode_return', 0.0):.4f}")

    t0 = time.time()
    bt = sdk.backtest(args.ticker, args.start, args.end)
    m = bt.metrics
    print(
        f"backtest ok in {time.time() - t0:.2f}s "
        f"total_return={m.total_return:+.3f} sharpe={m.sharpe:+.3f} "
        f"mdd={m.max_drawdown:.3f} wr={m.win_rate:.3f} trades={bt.n_trades}"
    )

    t0 = time.time()
    pred = sdk.predict_next(args.ticker, args.start, args.end)
    print(
        f"predict_next ok in {time.time() - t0:.2f}s "
        f"action={pred.action} vscore={pred.vscore:.1f} "
        f"reasoning='{pred.reasoning}' overlay_len={len(pred.future_prices)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
