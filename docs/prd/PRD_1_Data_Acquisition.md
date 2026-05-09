# PRD 1: Data Acquisition, Caching, and Feature Engineering

## 1. Objective

Build a rate-limit-aware data layer that fetches daily OHLCV bars from **Yahoo Finance via `yfinance`** for any ticker — either selected from a suggestion dropdown or typed in a custom-ticker field — caches results to Parquet, falls back to CSV when both the cache and the live API are unavailable, and produces fixed-shape feature windows ready for the Dueling DQN trading environment in PRD 2.

The layer is exposed as a single SDK entry point: `TradingSDK.prepare_data(ticker, start, end)`.

## 2. Requirements

### 2.1 Data Source and Bars
- **Source:** `yfinance` (no API key; scrapes Yahoo's public endpoints).
- **Bars:** Daily OHLCV, `interval="1d"`.
- **Default range:** Last 10 years ending today (`start = today − 10y`, `end = today`).
- **User override:** `start` and `end` (ISO `YYYY-MM-DD`) accepted from the UI's date pickers.
- **Required columns enforced** after download: `Open, High, Low, Close, Volume`.

### 2.2 Suggested Ticker List
The following 10 tickers populate the UI's ticker dropdown as a convenience:
`AAPL, MSFT, GOOGL, AMZN, META, NVDA, TSLA, SPY, QQQ, JPM`.

These are **suggestions only** — the dropdown does not skip training. Every ticker, suggested or custom, runs the full **Prepare Data → Train Model → Run Backtest → Predict Next** pipeline at runtime against the user-chosen date range. (The training step transparently reuses an existing checkpoint when one matches the exact `(ticker, start, end)` tuple — see PRD 2 §2.4.)

### 2.3 Custom-Ticker Flow
For any ticker outside the suggestion list:
1. The UI's custom-ticker text field accepts the symbol (uppercased on entry).
2. `prepare_data` performs the full fetch → preprocess → window pipeline.
3. The Train Model button becomes enabled; the user trains on demand.
4. After training, the resulting `.pt` and meta JSON are persisted under `models/`.

### 2.4 ApiGatekeeper (Rate Limiter)
Reads `config/rate_limits.json`:
- `requests_per_minute: 10`
- `requests_per_hour: 100`
- `max_concurrent: 2`
- `burst: 5 requests / 10 seconds`
- `retries: 3` with exponential back-off (1 s, 2 s, 4 s).

Implementation:
- Token-bucket plus sliding-window counter.
- All `yfinance` calls in `yfinance_fetcher.py` MUST go through the gatekeeper.
- Raises `RateLimitExceeded` after retries exhausted; never silently drops.

### 2.5 Three-Tier Fetch Chain
`data_loader.fetch(ticker, start, end)` resolves bars in this order:
1. **Parquet cache** at `data/raw/{ticker}_{start}_{end}.parquet` (snappy compression). If present and non-empty, return it.
2. **yfinance live** call through `ApiGatekeeper`. On success, write the parquet file and return.
3. **CSV fallback** at `data/raw/{ticker}.csv` with `Date` as index. Used when both the cache and the live call fail. If it too is missing, raise `DataUnavailable` with a clear message.

### 2.6 Feature Engineering (`preprocessor.py`, uses `pandas_ta`)
**8 base features per bar**, all min-max scaled to `[0, 1]` using statistics fitted on the **training split only** (no leakage):

| # | Feature        | Definition                                  |
|---|----------------|---------------------------------------------|
| 1 | `log_return`   | `log(Close_t / Close_{t-1})`                |
| 2 | `rsi_14`       | Relative Strength Index, 14-period          |
| 3 | `macd`         | MACD line (fast=12, slow=26)                |
| 4 | `macd_signal`  | MACD signal line (9)                        |
| 5 | `macd_hist`    | MACD histogram (`macd − macd_signal`)       |
| 6 | `bb_pct`       | Bollinger %B (length=20, σ=2)               |
| 7 | `vwap_dist`    | `(Close − VWAP_20) / VWAP_20`               |
| 8 | `volume_norm`  | z-scored Volume, then min-max scaled        |

**2 portfolio-state slots** populated at runtime by the trading environment:
- `position` ∈ {-1, 0, +1} → mapped to {0.0, 0.5, 1.0}.
- `unrealised_pnl` — current open-trade PnL, scaled.

Both default to `0.0` in offline preprocessing; the environment overwrites them per step.

**Total: `FEATURES_COUNT = 10` per timestep.** Defined as a binding constant in `src/backend/utils/constants.py`.

### 2.7 Windowing
- Sliding window of `window_size = 30` bars.
- Output shape: `(N_windows, 30, 10)`, `dtype=float32`.
- Stride = 1.
- Windows that would cross the train/test boundary are dropped.

### 2.8 Train/Test Split
- **Default:** 80% train / 20% test, **chronological** (no shuffle).
- The splitter accepts alternative ratios via `config/setup.json` so the choice is reversible without code changes.
- Split point is computed on the bar index, then windows are emitted separately for each split to prevent boundary leakage.
- The min-max scaler is **fit on the train split only**; transform is applied to both splits using the train statistics.

### 2.9 Warm-up Drop
- Drop the first **33 bars** before windowing (max of MACD-26 + signal-9 warm-up). Guarantees no NaNs leak into the feature windows.

### 2.10 Configuration (`config/setup.json`)
```json
{
  "window_size": 30,
  "features_count": 10,
  "base_features": ["log_return", "rsi_14", "macd", "macd_signal",
                    "macd_hist", "bb_pct", "vwap_dist", "volume_norm"],
  "portfolio_features": ["position", "unrealised_pnl"],
  "split": {"mode": "80_20", "train": 0.8, "val": 0.0, "test": 0.2},
  "interval": "1d",
  "history_years": 10,
  "known_tickers": ["AAPL", "MSFT", "GOOGL", "AMZN", "META",
                    "NVDA", "TSLA", "SPY", "QQQ", "JPM"]
}
```

### 2.11 SDK Surface
```python
class TradingSDK:
    def prepare_data(self, ticker: str, start: str, end: str) -> PreparedData: ...
```

`PreparedData` is a dataclass holding:
- raw OHLCV DataFrame,
- feature DataFrame (8 base features post-scaling),
- train/test windows (`np.ndarray`, `(N, 30, 10)` each),
- fitted scaler,
- split indices,
- metadata (ticker, start, end, suggested-vs-custom flag).

## 3. Acceptance Criteria

1. `prepare_data("AAPL", "2015-01-01", "2025-01-01")` returns within ~5 s on a warm cache and produces train/test windows of shape `(*, 30, 10)`, `float32`.
2. Cold-fetch path writes a parquet file under `data/raw/`.
3. With network disabled and no parquet present, the CSV fallback is used when present and a clear `DataUnavailable` is raised when it is not.
4. `ApiGatekeeper` enforces all four limits — verified by a unit test that fires 12 calls in 60 s and observes the 11th delayed.
5. `FEATURES_COUNT == 10` and `WINDOW_SIZE == 30` are enforced as constants; any divergence in shapes raises an assertion at the SDK boundary.
6. The scaler is fitted on training data only — a unit test confirms test-split feature stats are not used during fit.
7. The custom-ticker flow succeeds end-to-end for at least one symbol not in the suggested list (e.g., `AMD`).
8. All eight base features are non-NaN after warm-up; the first 33 bars are dropped before windowing.

## 4. Environment & Dependencies (project-wide)

The data layer itself is CPU/IO-bound, but the project ships one `requirements.txt` for the whole repo, and the model/training/UI tiers require CUDA — see PRD 2 for the full rationale. Locking this here so all three PRDs stay aligned.

**Hardware target:** NVIDIA RTX 5080 (Blackwell, sm_120, 16 GB VRAM, driver ≥ 591.86).

**PyTorch build:** must support sm_120. Stable wheels for CUDA 12.4 (`cu124`) **do not** include Blackwell kernels and will fail with `"no kernel image is available for execution on the device"`. Install one of:
- `torch` ≥ 2.6 with CUDA 12.8 wheels (`--index-url https://download.pytorch.org/whl/cu128`) once tagged stable, **or**
- the PyTorch nightly with cu128 in the meantime: `pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128`.

**`requirements.txt` (pinned, GPU build):**
```
# --- PyTorch (CUDA 12.8, Blackwell-capable) ------------------------------
# Install via:
#   pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
# These are recorded here for documentation; the actual install line above
# pulls them from the nightly index.
torch>=2.6.0.dev
# torch.compile + Triton are bundled with the wheel.

# --- Data layer ----------------------------------------------------------
yfinance>=0.2.40
pandas>=2.2
pandas_ta>=0.3.14b
pyarrow>=15.0          # parquet I/O (snappy)
numpy>=1.26
scikit-learn>=1.4      # min-max scaler

# --- UI ------------------------------------------------------------------
PyQt6>=6.6
pyqtgraph>=0.13
mplfinance>=0.12       # fallback candlestick renderer

# --- Telemetry -----------------------------------------------------------
psutil>=5.9
nvidia-ml-py>=12.535   # pynvml; required for GPU telemetry

# --- Tooling -------------------------------------------------------------
pytest>=8.0
pytest-qt>=4.4
ruff>=0.4
black>=24.4
mypy>=1.10
```

CUDA self-check at SDK construction: see PRD 2 §preamble and PRD 3 §2.11.

## 5. Files to Create

- `src/backend/sdk/trading_sdk.py` (`prepare_data` only at this stage)
- `src/backend/data/api_gatekeeper.py`
- `src/backend/data/yfinance_fetcher.py`
- `src/backend/data/csv_fallback.py`
- `src/backend/data/data_loader.py`
- `src/backend/data/preprocessor.py`
- `src/backend/data/windowing.py`
- `src/backend/data/splitter.py`
- `src/backend/utils/config_loader.py`
- `src/backend/utils/constants.py`
- `src/backend/utils/paths.py`
- `src/backend/utils/logger.py`
- `config/setup.json`
- `config/rate_limits.json`
- `requirements.txt`
- `tests/backend/data/test_api_gatekeeper.py`
- `tests/backend/data/test_data_loader.py`
- `tests/backend/data/test_preprocessor.py`
- `tests/backend/data/test_windowing.py`
- `tests/backend/data/test_splitter.py`
