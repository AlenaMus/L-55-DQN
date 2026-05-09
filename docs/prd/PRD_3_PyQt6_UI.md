# PRD 3: PyQt6 Desktop Dashboard

## 1. Objective

Provide a desktop GUI that wraps the SDK so a non-developer can:

1. Pick a ticker (suggestion dropdown **or** custom-typed symbol).
2. Choose a date range (default: last 10 years).
3. Walk the four-button pipeline: **Prepare Data → Train Model → Run Backtest → Predict Next**.
4. See a candlestick chart with a 20-bar future-price overlay, a BUY/SELL/HOLD action gauge with a Vscore confidence bar, plain-language reasoning, and live system telemetry.

Layout, colors, and behavior follow the four screenshots in `UI_Requirements/`.

## 2. Requirements

### 2.1 Top Control Bar (single horizontal row)
In the exact order shown in the screenshots:

1. **Ticker dropdown** — `QComboBox` populated from `config/setup.json["known_tickers"]`.
2. **Custom ticker text field** — `QLineEdit` accepting any uppercase symbol; when non-empty it overrides the dropdown selection.
3. **Start date** — `QDateEdit`, default `today − 10 years`.
4. **End date** — `QDateEdit`, default `today`.
5. Four action buttons in this exact order: **Prepare Data**, **Train Model**, **Run Backtest**, **Predict Next**.

**Sequential enable rules** (single state machine in `controllers/app_controller.py`):
- `Prepare Data` is always enabled (provided ticker is non-empty and dates are valid).
- `Train Model` is enabled after `Prepare Data` succeeds. **Suggested and custom tickers behave identically** — there is no "skip training for known tickers" path. If a checkpoint already exists for the exact `(ticker, start, end)` tuple, the train step short-circuits and reuses it; the UI shows `"loaded cached model"` in the status bar but the click is still required.
- `Run Backtest` is enabled after a model is loaded (cached or freshly trained).
- `Predict Next` is enabled after `Run Backtest` succeeds — matches the dim "Predict Next" in screenshot 1.

### 2.2 Left Panel — Candlestick Chart
- `pyqtgraph` with a custom candle item (preferred — embeds cleanly in Qt, lighter than matplotlib). Fallback: `mplfinance` if pyqtgraph proves limiting.
- **Bullish (Close ≥ Open):** green `#00C853`.
- **Bearish (Close < Open):** red `#D50000`.
- Black background, faint grey grid.
- Hover crosshair with OHLC tooltip.
- **Future-price overlay:** drawn after `Predict Next` runs; cyan `#00E5FF`, dashed line, optional small markers where the projected action changes. Cleared whenever the ticker or date range changes.

### 2.3 Right Panel (vertical stack)
1. **Action Gauge** — `QFrame` containing:
   - Title `"Predicted Action"`, centered.
   - Large action label: `WAITING` (grey) until predict runs, then `BUY` (green), `SELL` (red), or `HOLD` (amber).
   - `Confidence:` label + `QProgressBar` 0–100 driven by Vscore.
2. **System Telemetry** — `QFrame` updated every 1 s by a `QTimer`:
   - `Memory: {MB}` — process RSS (host).
   - `CPU: {%}` — overall CPU.
   - `GPU: {name} {util%} | VRAM {used}/{total} MiB` — GPU is **mandatory** (the SDK refuses to start without CUDA, see PRD 2 §preamble). The label shows the device name (e.g., `"NVIDIA GeForce RTX 5080"`), utilization %, and VRAM usage from `pynvml`. If the app is somehow launched on a CPU-only machine the UI shows a fatal-error overlay rather than a degraded telemetry line.
3. **Reasoning** — `QLabel` with word-wrap, default `"Explanation will appear here."`, replaced by the SDK reasoning string after Predict.

### 2.4 Status Bar (bottom, 5 segments left → right)
- **Device:** always `CUDA:<n> ({GPU name})` — e.g., `"CUDA:0 (RTX 5080)"`. CPU is never shown; if CUDA is unavailable the app refuses to launch with a clear message.
- **Backend state:** `Ready`, `Fetching data…`, `Training…`, `Backtesting…`, `Predicting…`, `Error: <msg>`.
- **Loaded models:** count of `.pt` files in `models/`.
- **Progress message:** transient — final reward after train, total return after backtest, prediction summary after predict. During training also shows `"step k/N · loss x.xx · VRAM y MiB"`.
- **Spinner / progress bar** during long operations.

### 2.5 Threading Model — UI Never Blocks
Every long operation runs on a `QThread` worker exposing Qt signals:
- `started`, `progress(int)`, `message(str)`, `finished(payload)`, `error(str)`.

Workers:
- `DataWorker` — `prepare_data`.
- `TrainWorker` — `train`, with episode/step progress.
- `BacktestWorker` — `backtest`, with step progress.
- `PredictWorker` — `predict_next`.
- `TelemetryWorker` — `QTimer`-driven sampler at 1 Hz.

`MainWindow` connects worker signals to status-bar updates and to the button-enable state machine in `controllers/app_controller.py`. Workers are cancellable via a thread-safe flag; cancellation re-enables the appropriate buttons. **No `QObject` is created or mutated outside the UI thread** (verified by `pytest-qt` tests with `qtbot.waitSignal`).

### 2.6 Telemetry Sources (`backend/telemetry/`)
- **Memory:** `psutil.Process(os.getpid()).memory_info().rss` → MB.
- **CPU:** `psutil.cpu_percent(interval=None)`.
- **GPU (required):** `pynvml`:
  - `nvmlDeviceGetName(0)` → device name string (cached at startup).
  - `nvmlDeviceGetUtilizationRates(0).gpu` → utilization %.
  - `nvmlDeviceGetMemoryInfo(0)` → `used` / `total` MiB.
  - Plus `torch.cuda.max_memory_allocated() / 1024**2` for **process-local** peak VRAM (distinct from the device-wide total above).
- A startup self-check verifies `torch.cuda.is_available()` and that `pynvml.nvmlDeviceGetCount() ≥ 1`; a failure aborts launch with a clear error dialog.

### 2.7 Reasoning Generation
- The reasoning string is produced **inside the SDK** (`inference/reasoning.py`) and consumed verbatim by the UI; the UI never inspects raw indicators.
- Format: a comma-joined list of clauses such as
  `"RSI Oversold (24.7), MACD Bullish cross, Bollinger %B at lower band, Volume spike +52%"`.
- If no clause fires, fall back to `"No clear signal."`.

### 2.8 Future-Price Overlay
- Receives an `np.ndarray` of `N = 20` future closes plus an action sequence from `inference/future_overlay.py`.
- Drawn on the candlestick widget as a dashed cyan line.
- Cleared on ticker / date-range change.
- Labeled in a small caption beneath the chart: `"Model belief — not a forecast."`

### 2.9 Theming
- Dark theme matching the screenshots (black chart background, grey panels, white text, green/red candles).
- Centralized in `src/ui/styles/dark_theme.qss` and `src/ui/styles/colors.py`.

### 2.10 Error Handling
- Worker `error` signals update the status bar and pop a non-blocking toast (a `QLabel` overlay that fades after 4 s); never a modal dialog during background work.
- Validation errors (empty ticker, end < start, malformed symbol) are surfaced inline next to the offending control.

### 2.11 Application Entry-Point
- `python -m src.ui.app` launches the dashboard.
- `app.py` instantiates `QApplication`, applies the theme, runs the **CUDA self-check** (aborts with a fatal error dialog showing the install instructions if CUDA is missing), creates the `MainWindow`, instantiates `TradingSDK`, and wires `AppController`.

## 3. Acceptance Criteria

1. Launching the app shows the layout from screenshot 1: control bar populated, empty chart, "WAITING" gauge at 0% confidence, telemetry zeros, reasoning placeholder, status bar showing device + `Ready`.
2. Selecting `AAPL` from the dropdown and clicking `Prepare Data` populates the chart within ~5 s without freezing the UI (telemetry continues to tick during the fetch).
3. Both suggestion-list tickers and custom tickers walk all four buttons in order; `Train Model` always runs (or hits the checkpoint cache for the same range, in which case the UI shows `"loaded cached model"`).
4. `Predict Next` updates the action gauge to BUY/SELL/HOLD with a non-zero confidence, fills the reasoning text, and overlays 20 future closes on the chart in cyan dashes.
5. Telemetry labels update at ≥ 1 Hz with non-zero GPU utilization and rising VRAM during a training run on the RTX 5080.
8. Launching the app on a CPU-only machine shows a fatal-error dialog with install instructions for the CUDA-enabled PyTorch wheel and exits non-zero.
6. Cancelling a training run via a Cancel control (or closing the window) stops the worker thread within 2 s and leaves the model directory in a consistent state (no half-written `.pt`).
7. No `QObject` is created or mutated outside the UI thread (verified by `pytest-qt`).

## 4. Files to Create

- `src/ui/app.py`
- `src/ui/main_window.py`
- `src/ui/widgets/control_bar.py`
- `src/ui/widgets/candlestick_chart.py`
- `src/ui/widgets/action_gauge.py`
- `src/ui/widgets/telemetry_panel.py`
- `src/ui/widgets/reasoning_panel.py`
- `src/ui/widgets/status_bar.py`
- `src/ui/workers/data_worker.py`
- `src/ui/workers/train_worker.py`
- `src/ui/workers/backtest_worker.py`
- `src/ui/workers/predict_worker.py`
- `src/ui/workers/telemetry_worker.py`
- `src/ui/controllers/app_controller.py`
- `src/ui/styles/dark_theme.qss`
- `src/ui/styles/colors.py`
- `src/backend/telemetry/system_monitor.py`
- `src/backend/telemetry/gpu_monitor.py`
- `tests/ui/test_main_window_smoke.py`
- `tests/ui/test_workers_signals.py`
