"""Top-level SDK facade: ``prepare_data``, ``train``, ``backtest``, ``predict_next``.

The SDK is the single entry point the UI calls. It composes the data
pipeline, model, trainer, backtester, and predictor; persists checkpoints;
and asserts the CUDA invariant at construction (CLAUDE.md §6.1).
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Callable, Optional

from src.backend.backtest.backtester import Backtester, BacktestResult
from src.backend.inference.predictor import Prediction, Predictor
from src.backend.models.dueling_dqn import DuelingDQN
from src.backend.sdk.data_pipeline import prepare as run_pipeline
from src.backend.sdk.env_factory import build_env
from src.backend.sdk.prepared_data import PreparedData
from src.backend.training import checkpoint as ckpt
from src.backend.training.trainer import Trainer
from src.backend.utils.config_loader import get_section
from src.backend.utils.device import apply_cuda_flags, assert_cuda, gpu_name
from src.backend.utils.logger import get_logger

_log = get_logger("dqn.sdk")


class TradingSDK:
    """Facade composing data, model, training, backtest, and inference."""

    def __init__(self) -> None:
        """Construct the SDK; asserts CUDA and applies Blackwell flags.

        Raises:
            CudaUnavailable: If no CUDA-capable GPU is available.
        """
        assert_cuda()
        apply_cuda_flags()
        self.cfg: dict[str, Any] = {
            "data": dict(get_section("data")),
            "env": dict(get_section("env")),
            "model": dict(get_section("model")),
            "training": dict(get_section("training")),
        }
        self._prepared: dict[tuple[str, str, str], PreparedData] = {}
        self._backtests: dict[tuple[str, str, str], BacktestResult] = {}
        _log.info("SDK ready on %s", gpu_name() or "(no GPU)")

    def prepare_data(self, ticker: str, start: str, end: str) -> PreparedData:
        """Fetch, preprocess, window, and split for one ``(ticker, start, end)``.

        Args:
            ticker: Ticker; case-insensitive (uppercased internally).
            start: ISO ``YYYY-MM-DD`` start (inclusive).
            end: ISO ``YYYY-MM-DD`` end (exclusive).

        Returns:
            A populated :class:`PreparedData`.
        """
        ticker_u = ticker.upper().strip()
        start, end = self._normalize_dates(start, end)
        prepared = run_pipeline(
            ticker_u, start, end,
            interval=self.cfg["data"]["interval"],
            known=list(self.cfg["data"]["known_tickers"]),
        )
        self._prepared[(ticker_u, start, end)] = prepared
        return prepared

    def train(
        self,
        ticker: str,
        start: str,
        end: str,
        force_retrain: bool = False,
        episodes: int | None = None,
        progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        """Train (or load cached) Dueling DQN for ``(ticker, start, end)``.

        ``force_retrain`` bypasses the cache; ``episodes`` overrides the
        config; ``progress_cb`` and ``cancel_cb`` are forwarded to
        :meth:`Trainer.fit`. Returns the persisted meta dict.
        """
        ticker_u = ticker.upper().strip()
        if not force_retrain and ckpt.has_checkpoint(ticker_u, start, end):
            _log.info("checkpoint cache hit %s %s..%s", ticker_u, start, end)
            return ckpt.load(DuelingDQN(), ticker_u, start, end)
        prepared = self._prepared.get((ticker_u, start, end)) or self.prepare_data(ticker_u, start, end)
        env = build_env(prepared, "train", self.cfg["env"])
        override: dict[str, Any] = {"episodes": int(episodes)} if episodes is not None else {}
        trainer = Trainer(env, override=override or None)
        result = trainer.fit(progress_cb=progress_cb, cancel_cb=cancel_cb)
        meta: dict[str, Any] = {
            "ticker": ticker_u, "start": start, "end": end, "seed": result.seed,
            "hyperparams": result.hyperparams,
            "best_episode_return": result.best_episode_return,
            "last_episode_return": result.last_episode_return,
            "train_seconds": result.train_seconds,
            "vscore": {"q_max_min": 0.0, "q_max_max": 1.0}}
        ckpt.save(trainer.model, ticker_u, start, end, meta)
        _log.info("trained + saved %s in %.1fs", ticker_u, result.train_seconds)
        return meta

    def backtest(self, ticker: str, start: str, end: str) -> BacktestResult:
        """Run a greedy backtest on the held-out test split.

        Args:
            ticker: Ticker symbol.
            start: ISO start.
            end: ISO end.

        Returns:
            A populated :class:`BacktestResult`.
        """
        ticker_u = ticker.upper().strip()
        prepared = self._prepared.get((ticker_u, start, end)) or self.prepare_data(ticker_u, start, end)
        if not ckpt.has_checkpoint(ticker_u, start, end):
            self.train(ticker_u, start, end)
        model = DuelingDQN().to("cuda:0")
        ckpt.load(model, ticker_u, start, end)
        env = build_env(prepared, "test", self.cfg["env"])
        result = Backtester(model, env).run()
        ckpt.update_meta(ticker_u, start, end, {
            "vscore": {"q_max_min": result.q_max_min, "q_max_max": result.q_max_max},
            "metrics": {
                "total_return": result.metrics.total_return,
                "sharpe": result.metrics.sharpe,
                "max_drawdown": result.metrics.max_drawdown,
                "win_rate": result.metrics.win_rate,
            },
        })
        self._backtests[(ticker_u, start, end)] = result
        return result

    def predict_next(self, ticker: str, start: str, end: str) -> Prediction:
        """Produce a one-step :class:`Prediction` for the most recent window.

        Args:
            ticker: Ticker symbol.
            start: ISO start.
            end: ISO end.

        Returns:
            Populated :class:`Prediction`.
        """
        ticker_u = ticker.upper().strip()
        prepared = self._prepared.get((ticker_u, start, end)) or self.prepare_data(ticker_u, start, end)
        if not ckpt.has_checkpoint(ticker_u, start, end):
            self.train(ticker_u, start, end)
            self.backtest(ticker_u, start, end)
        predictor = Predictor(ticker_u, start, end)
        last_window = (
            prepared.test_windows[-1] if prepared.test_windows.size > 0 else prepared.train_windows[-1]
        )
        return predictor.predict_next(last_window, prepared.meta["unscaled"], prepared.ohlcv)

    def invalidate(self, ticker: str, start: str, end: str) -> None:
        """Drop in-memory caches for one ``(ticker, start, end)`` (disk untouched)."""
        key = (ticker.upper().strip(), start, end)
        self._prepared.pop(key, None)
        self._backtests.pop(key, None)

    def clear_in_memory_caches(self) -> None:
        """Drop all in-memory PreparedData/BacktestResult refs (disk untouched)."""
        self._prepared.clear()
        self._backtests.clear()

    @staticmethod
    def _normalize_dates(start: str, end: str) -> tuple[str, str]:
        """Default empty dates to last 10y..today; returns ISO strings."""
        today = date.today()
        end = end or today.isoformat()
        start = start or (today - timedelta(days=365 * 10)).isoformat()
        return start, end
