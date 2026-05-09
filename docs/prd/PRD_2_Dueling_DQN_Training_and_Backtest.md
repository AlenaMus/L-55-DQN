# PRD 2: Dueling DQN — Architecture, Training, Backtest, Inference

## 1. Objective

Implement the **Dueling DQN** architecture (Wang et al. 2016) — two parallel heads on a shared body computing a state-value `V(s)` and an action-advantage `A(s,a)`, combined as

```
Q(s, a) = V(s) + (A(s, a) − mean_a A(s, ·))
```

— train it at **runtime** on user-prepared OHLCV feature windows, backtest the trained policy on the held-out 20% test split, and provide one-step inference for the UI: `BUY / SELL / HOLD` + `Vscore` + reasoning text + a 20-bar future-price overlay.

This PRD is the educational core of the project. A learner should be able to read the implementation top-to-bottom and identify every component of the Dueling DQN paper.

**No pretrained models are bundled.** Every ticker — suggested or custom — is trained at runtime against the user's chosen date range. Trained `.pt` files are cached locally so re-running the same `(ticker, start, end)` configuration is instant.

**Hardware target: NVIDIA GPU (CUDA) is required.** All model construction, training, backtest rollout, and inference run on `device = "cuda"`. CPU fallback is **not supported** — the SDK raises `CudaUnavailable` at construction if `torch.cuda.is_available()` is `False`. Reference target: RTX 5080 (Blackwell, sm_120, 16 GB VRAM).

## 2. Requirements

### 2.1 Trading Environment (`env/trading_env.py`)
- Gymnasium-style API: `reset()`, `step(action)`, `render()`.
- **Observation:** the next 30×10 window emitted by `windowing.py`, with the last two columns (`position`, `unrealised_pnl`) **overwritten** with the agent's current portfolio state at each step.
- **Action space:** `Discrete(3)` — `BUY = 0`, `SELL = 1`, `HOLD = 2`.
- **Position model — long-only:**
  - `BUY` from flat → open long with all available cash.
  - `SELL` from long → close long.
  - `HOLD` → no-op.
  - `BUY` while long or `SELL` while flat → no-op (no penalty beyond opportunity cost from missed trades).
- **Cash and PnL:** track `cash`, `shares`, `entry_price`, `unrealised_pnl`, `realised_pnl`. Use the **next bar's open** as the fill price for executed actions; `HOLD` is free.
- **Transaction cost:** `0.05%` per trade, configurable in `setup.json`.
- **Termination:** end of bar series, or equity ≤ 0 (bankrupt).

### 2.2 Reward (`env/reward.py`)
- **Default formula:** `r_t = Δ(equity_t) / equity_{t−1} − fee`
  (PnL Δ as a fraction of prior equity, minus the transaction-cost fraction when a trade fired this step).
- Implemented behind a small strategy interface so an alternative reward (e.g., Sharpe-shaped) can be swapped in via config without touching the environment.

### 2.3 Dueling DQN Architecture (`models/dueling_dqn.py`)
**Input:** `(batch, 30, 10)` window.

**Body — Conv1D** (in `nn_blocks.py`):
- Reshape to `(batch, 10, 30)` (channels-first for `Conv1d`).
- Block 1: `Conv1d(10 → 32, kernel=3, padding=1)` → `ReLU` → `Conv1d(32 → 32, kernel=3, padding=1)` → `ReLU`.
- Block 2: `Conv1d(32 → 64, kernel=3, padding=1)` → `ReLU` → `Conv1d(64 → 64, kernel=3, padding=1)` → `ReLU`.
- Global average pool over time → `(batch, 64)`.

**Heads:**
- **Value stream `V(s)`:** `Linear(64 → 128)` → `ReLU` → `Linear(128 → 1)`.
- **Advantage stream `A(s, a)`:** `Linear(64 → 128)` → `ReLU` → `Linear(128 → 3)`.

**Combine** (in a clearly named method `_combine_streams(V, A)` with a docstring citing Wang et al. 2016):
```
Q = V + (A − A.mean(dim=-1, keepdim=True))
```

**Educational baseline:** `models/dqn.py` implements a vanilla single-head DQN with the same Conv1D body so a learner can compare side-by-side. Only the Dueling variant is wired through the SDK and used for training/backtest/inference.

### 2.4 Training Loop (`training/trainer.py`)
- **Device:** `cuda:0`. Verified at trainer construction; raises `CudaUnavailable` otherwise. All tensors (model, replay-buffer samples, targets) live on GPU during the optimization step.
- **Replay buffer:** uniform, capacity `100_000` transitions `(state, action, reward, next_state, done)`. Stored on CPU as `float16` to bound host memory; `sample(batch)` returns tensors moved to `cuda` with `non_blocking=True` and a pinned-memory staging buffer for fast transfer.
- **Target network:** soft updates with `τ = 0.005` every step (or hard update every 1000 steps via config flag).
- **ε-greedy schedule:** linear decay from `1.0 → 0.05` over the first 50% of training episodes.
- **Optimizer:** Adam, `lr = 1e-4`. Lives on GPU.
- **Loss:** Smooth-L1 (Huber).
- **Gradient clipping:** norm ≤ 10.
- **Batch size:** 64 default; expose `cuda_batch_size` in `setup.json` so the user can scale up on the RTX 5080's 16 GB (256–512 is comfortable for this workload).
- **Episode budget:** 200 episodes default; configurable in `setup.json` and overridable by the UI's Train button.
- **Mixed precision (always on):** `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` for the forward pass + `torch.amp.GradScaler` for the backward pass. BF16 is preferred on Blackwell (sm_120) for numerical stability vs FP16; `setup.json` exposes `amp_dtype: "bf16"|"fp16"`.
- **CUDA performance flags:** `torch.backends.cudnn.benchmark = True`, `torch.set_float32_matmul_precision("high")` (TF32 enabled for FP32 matmuls). `torch.compile(model, mode="reduce-overhead")` is enabled by default and disable-able via `setup.json["model"]["compile"]: false` for debugging.
- **Determinism:** seed numpy, torch, and python's `random`; record seed in the meta JSON. Note that with `cudnn.benchmark=True` and AMP, runs are not bitwise-deterministic — this is documented and acceptable for the educational goal.
- **Checkpoint cache:** `train(ticker, start, end)` first checks for an existing checkpoint matching the exact `(ticker, start, end)` tuple. If present and `force_retrain=False`, load it instead of retraining. Checkpoints are saved on CPU (`state_dict` moved with `.cpu()`) for portability and reloaded onto `cuda:0`.
- **VRAM telemetry:** every N=100 training steps, log `torch.cuda.max_memory_allocated()` and reset peaks; surface to the UI's status bar.
- **Save layout:**
  - Weights: `models/{ticker}_{start}_{end}_dueling_dqn.pt`.
  - Meta: `models/_meta/{ticker}_{start}_{end}_meta.json` (seed, hyperparams, best metrics, Vscore running stats — see §2.6).

### 2.5 Backtest (`backtest/backtester.py`)
- Loads weights onto `cuda:0` and rolls the policy on the held-out 20% split with `ε = 0` (pure exploitation). All Q-value evaluations run inside `torch.inference_mode()` + `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` for throughput.
- Records the full equity curve, action sequence, and per-step Q-values (used to populate Vscore running stats).
- Computes metrics in `backtest/metrics.py`:
  - **Total Return:** `(equity_end / equity_start) − 1`.
  - **Sharpe ratio:** annualized, daily resolution, `r_f = 0`.
  - **Max Drawdown:** worst peak-to-trough drop on the equity curve.
  - **Win rate:** closed-trade hit ratio.
- Returns a `BacktestResult` dataclass for the UI.

### 2.6 Inference (`inference/predictor.py`)
- `predict_next(ticker, start, end)` loads the matching checkpoint onto `cuda:0`, takes the most recent 30×10 window with current portfolio-state slots, runs `torch.inference_mode()` + `autocast(bf16)`, and returns a `Prediction` dataclass:
  - **action:** `argmax_a Q(s, a)` ∈ `{BUY, SELL, HOLD}`.
  - **vscore:** **max-Q normalized** using running min/max of `maxQ` observed during the most recent backtest, scaled to `[0, 100]` and clamped. The running stats are persisted in the meta JSON and used by `inference/vscore.py`.
  - **reasoning:** rule-based string built from the latest indicator values in `inference/reasoning.py`. Clauses fire on:
    - RSI < 30 → `"RSI Oversold (xx.x)"`.
    - RSI > 70 → `"RSI Overbought (xx.x)"`.
    - MACD line crosses signal → `"MACD Bullish/Bearish cross"`.
    - Bollinger %B < 0.05 or > 0.95 → `"Bollinger %B at lower/upper band"`.
    - Volume z-score > 2 → `"Volume spike +xx%"`.
  - Falls back to `"No clear signal."` if no clause fires.
  - **future_overlay:** `inference/future_overlay.py` projects N=20 future bars using a naïve random-walk-around-last-close price model stepped through the policy autoregressively. **Clearly labeled "model belief, not forecast"** in the API surface and the UI.

## 3. Acceptance Criteria

1. `models/dueling_dqn.py` exposes a `DuelingDQN` class whose `forward` returns `Q` of shape `(batch, 3)`. A unit test asserts `Q == V + (A − A.mean(dim=-1, keepdim=True))` exactly.
2. Training one AAPL episode completes in **under 5 s on the RTX 5080** (sm_120, BF16 autocast). 200 episodes complete in under ~15 minutes.
3. SDK construction raises `CudaUnavailable` on a machine without a CUDA-capable GPU. `torch.cuda.is_available()` is asserted true at trainer, backtester, and predictor entry points; no silent CPU fallback anywhere.
4. After 200 episodes on AAPL, the Dueling DQN backtest either beats Buy-and-Hold on total return on the test split, **or** the trainer logs an explicit `"did not beat baseline"` diagnostic — no silent failures.
5. `BacktestResult` produces non-NaN values for `total_return`, `sharpe`, `max_drawdown`, `win_rate`.
6. `predict_next` returns one of `BUY/SELL/HOLD`, a Vscore in `[0, 100]`, and a reasoning string with at least one populated clause when any indicator is in an extreme zone.
7. The future-price overlay returns 20 future closes that begin at the last actual close (no gap discontinuity).
8. Unit tests cover: replay buffer FIFO behavior, target-net soft-update formula, ε-decay end-points, the dueling-combine identity, and the `(ticker, start, end)` checkpoint cache hit path. GPU-dependent tests are gated by a `@pytest.mark.gpu` marker.
9. Re-running `train` for the same `(ticker, start, end)` hits the checkpoint cache and skips retraining; passing `force_retrain=True` bypasses the cache.
10. Peak training VRAM at default `cuda_batch_size=64` stays under 4 GB on the RTX 5080; raising the batch size to 256 stays under 12 GB. Both points are recorded in the meta JSON.

## 4. Files to Create

- `src/backend/env/trading_env.py`
- `src/backend/env/reward.py`
- `src/backend/env/portfolio_state.py`
- `src/backend/models/nn_blocks.py`
- `src/backend/models/dqn.py`
- `src/backend/models/dueling_dqn.py`
- `src/backend/training/replay_buffer.py`
- `src/backend/training/target_network.py`
- `src/backend/training/epsilon_schedule.py`
- `src/backend/training/trainer.py`
- `src/backend/training/checkpoint.py`
- `src/backend/backtest/backtester.py`
- `src/backend/backtest/metrics.py`
- `src/backend/inference/predictor.py`
- `src/backend/inference/vscore.py`
- `src/backend/inference/reasoning.py`
- `src/backend/inference/future_overlay.py`
- `scripts/smoke_test_sdk.py`
- `tests/backend/env/test_trading_env.py`
- `tests/backend/models/test_dueling_dqn.py`
- `tests/backend/training/test_replay_buffer.py`
- `tests/backend/training/test_trainer.py`
- `tests/backend/backtest/test_metrics.py`
- `tests/backend/inference/test_predictor.py`
- `tests/backend/inference/test_vscore.py`
- `tests/backend/inference/test_reasoning.py`
