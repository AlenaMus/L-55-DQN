# DQN Trader SDK

A desktop application that trains and serves a **Dueling Deep Q-Network** to recommend **BUY / SELL / HOLD** actions for a chosen stock ticker, with a confidence **Vscore** and a 20-bar future-price overlay on a candlestick chart.

This is an **educational project** (course lesson **L-55-DQN**) — the goal is to learn DQN by implementing the Dueling DQN variant on a realistic task with a polished GUI, end-to-end runtime training, and live system telemetry.

---

## Features

- **Live data** from Yahoo Finance via `yfinance` (no API key) with rate-limited fetch, Parquet caching, and CSV fallback.
- **Runtime training** of a Dueling DQN (Conv1D body + Value/Advantage streams) per `(ticker, start, end)` configuration. Trained checkpoints are cached locally for instant reuse.
- **Backtest** on a held-out 20% test split with Total Return, Sharpe, Max Drawdown, and Win Rate.
- **One-step inference** that returns BUY/SELL/HOLD + Vscore + a plain-language reasoning string + a 20-bar projected price overlay.
- **PyQt6 dashboard** matching the screenshots in `UI_Requirements/`: candlestick chart, action gauge, system telemetry (CPU/GPU/VRAM), reasoning text, status bar.
- **GPU-only** (CUDA required) — built and tested on NVIDIA RTX 5080 (Blackwell, sm_120). BF16 mixed precision throughout.

---

## Project Layout

```
L-55-DQN/
├── CLAUDE.md                       Project rules (binding for any contributor)
├── README.md                       This file
├── requirements.txt                Pinned deps (CUDA 12.8 PyTorch wheel)
├── pyproject.toml
├── pytest.ini
│
├── UI_Requirements/                Reference screenshots for the dashboard layout
│
├── config/
│   ├── setup.json                  window_size, features, split, hyperparams
│   └── rate_limits.json            10/min, 100/hr, max_concurrent=2
│
├── data/raw/                       Parquet cache + CSV fallbacks (gitignored)
├── models/                         Runtime-trained checkpoints (gitignored)
│
├── docs/
│   ├── architecture/
│   │   └── DQN_Dueling_DQN_Architecture.md
│   ├── concepts/
│   │   └── Learning_Concepts.md
│   └── prd/
│       ├── PRD_1_Data_Acquisition.md            + _Tasks.json
│       ├── PRD_2_Dueling_DQN_Training_and_Backtest.md  + _Tasks.json
│       └── PRD_3_PyQt6_UI.md                    + _Tasks.json
│
├── scripts/
│   └── smoke_test_sdk.py
│
├── src/
│   ├── backend/                    All non-UI code (data, env, models, training,
│   │                               backtest, inference, telemetry, utils)
│   └── ui/                         PyQt6 dashboard (widgets, workers, controllers)
│
└── tests/                          Mirrors src/
```

Backend code and UI code live in **completely separate folders**. The UI imports from `src.backend.*`; the backend never imports from `src.ui.*`.

---

## Prerequisites

- **Python 3.11+**
- **NVIDIA GPU with CUDA 12.8+** (Blackwell sm_120 supported; tested on RTX 5080)
- **NVIDIA driver ≥ 591.86**
- Git, ~5 GB free disk for cached data + checkpoints

---

## Install

```bash
# Clone
git clone <this-repo> && cd L-55-DQN

# Create venv
python -m venv .venv
.venv\Scripts\activate           # Windows
# source .venv/bin/activate      # Linux/macOS

# Install PyTorch with CUDA 12.8 (Blackwell-capable)
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128

# Install the rest
pip install -r requirements.txt
```

Verify CUDA:

```python
import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0))   # Should show "NVIDIA GeForce RTX 5080" or similar
```

---

## Run

### GUI (primary entry point)

```bash
python -m src.ui.app
```

Walk the four buttons in order: **Prepare Data → Train Model → Run Backtest → Predict Next**.

- Pick a ticker from the dropdown (suggestion list: AAPL, MSFT, GOOGL, AMZN, META, NVDA, TSLA, SPY, QQQ, JPM) **or** type any symbol in the custom-ticker field.
- Default date range is the last 10 years; adjust with the date pickers.
- For a `(ticker, start, end)` you have already trained, the Train Model step short-circuits and reuses the cached `.pt` ("loaded cached model").
- After Predict, the chart shows a cyan dashed 20-bar future overlay and the right panel shows BUY/SELL/HOLD with a Vscore confidence bar.

### CLI smoke test

```bash
python scripts/smoke_test_sdk.py AAPL 2015-01-01 2025-01-01
```

Runs Prepare → Train (200 episodes) → Backtest → Predict and prints the action, Vscore, and four backtest metrics.

---

## Test

```bash
pytest -q                       # Full suite (skips GPU-marked tests on CPU-only machines)
pytest -q -m gpu                # GPU-only suite (requires CUDA)
ruff check src/                 # Lint
black --check src/              # Format check
mypy --strict src/backend/      # Type check
```

---

## Documentation

- **`CLAUDE.md`** — Project rules (LOC limits, docstring rules, PRD/Tasks structure, Definition of Done).
- **`docs/architecture/DQN_Dueling_DQN_Architecture.md`** — Architecture deep-dive: DQN, Dueling DQN, V/A streams, the Wang-2016 combine, target network, replay buffer, training loop, and why dueling helps.
- **`docs/concepts/Learning_Concepts.md`** — Glossary / learning aid for RL fundamentals (MDP, Bellman, Q-learning, ε-greedy, TD error, Huber loss, Double/Dueling DQN, prioritized replay) and trading terms (OHLCV, Sharpe, max drawdown, RSI, MACD, Bollinger).
- **`docs/prd/PRD_*`** — Three product requirement documents and their per-PRD task breakdowns (200+ tasks each, no duplicates).

---

## Non-goals

- Real-money trading or broker integration.
- Live/streaming market data — historical OHLCV only.
- Multi-asset portfolio optimization — single ticker per session.
- HTTP model serving — desktop app only.

---

## References

- Mnih et al., 2015 — *Human-level control through deep reinforcement learning* (original DQN).
- Wang et al., 2016 — *Dueling Network Architectures for Deep Reinforcement Learning*.
- van Hasselt et al., 2016 — *Deep Reinforcement Learning with Double Q-learning*.
- Schaul et al., 2016 — *Prioritized Experience Replay*.
