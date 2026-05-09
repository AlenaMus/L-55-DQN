# CLAUDE.md — DQN Trading System Project Requirements

This file defines the binding requirements, conventions, and deliverables for the
**DQN Trading System** project. Any contributor (human or AI assistant) MUST read
and follow these rules before producing code, documentation, or planning artifacts.

---

## 1. Project Goal

Build a desktop application that uses **Deep Q-Networks (DQN)** and
**Dueling DQN** to learn trading policies on historical OHLCV market data, and
exposes the workflow through a PyQt6 GUI:

- Fetch historical price data for a chosen ticker and date range.
- Train a DQN / Dueling DQN agent on a custom trading environment.
- Backtest the trained model and report performance metrics.
- Predict the next action (BUY / SELL / HOLD) with a confidence score and a
  short, human-readable reasoning explanation.

---

## 2. Repository Layout (mandatory)

```
L-55-DQN/
├── CLAUDE.md                       # This file (project rules)
├── README.md                       # Project overview & how to run
├── docs/
│   ├── architecture/
│   │   └── DQN_Dueling_DQN_Architecture.md   # Architecture deep-dive
│   ├── concepts/
│   │   └── Learning_Concepts.md              # Glossary / learning material
│   └── prd/
│       ├── PRD_1_Data_Acquisition.md
│       ├── PRD_1_Data_Acquisition_Tasks.json
│       ├── PRD_2_Dueling_DQN_Training_and_Backtest.md
│       ├── PRD_2_Dueling_DQN_Training_and_Backtest_Tasks.json
│       ├── PRD_3_PyQt6_UI.md
│       └── PRD_3_PyQt6_UI_Tasks.json
├── src/
│   ├── backend/                    # All non-UI Python code (data, models,
│   │                               #   env, training, backtest, inference,
│   │                               #   telemetry, utils)
│   └── ui/                         # PyQt6 application (widgets, workers,
│                                   #   styles, controllers, main window)
└── tests/                          # Mirrors src/ layout
```

**Rule:** Backend code and UI code MUST live in completely separate folders.
The UI imports from `src.backend.*`; the backend never imports from `src.ui.*`.

---

## 3. Coding Standards (binding)

### 3.1 Class size limit
Every class file MUST stay **at or under 150 lines of code** (excluding blank
lines and the module-level docstring). If a class needs more, split it into
collaborators (composition over bloat).

### 3.2 Function comments
Every function and method MUST have a clear comment block explaining:
- **What** it does (one-line summary).
- **Args** — name, type, meaning.
- **Returns** — type and meaning.
- **Raises** (only if it raises).

Use Google-style or NumPy-style docstrings consistently. Example:

```python
def select_action(self, state: np.ndarray, epsilon: float) -> int:
    """Pick an action using epsilon-greedy over current Q-values.

    Args:
        state: Observation vector of shape (state_dim,).
        epsilon: Probability of choosing a random action; in [0, 1].

    Returns:
        Integer action id in {0: HOLD, 1: BUY, 2: SELL}.
    """
```

### 3.3 Style
- Python 3.11+, type hints on every public function.
- Format with `black`, lint with `ruff`, type-check with `mypy --strict` on
  `src/backend/`.
- No magic numbers — use module-level constants.
- One class per file when possible; file name matches class in `snake_case`.

### 3.4 No silent failures
Validate inputs at module boundaries (UI inputs, API calls, file I/O). Inside
the backend, trust internal callers and let exceptions propagate.

---

## 4. Required Documentation

### 4.1 README.md (root)
Project overview, screenshots, install, run, test, troubleshooting.

### 4.2 docs/architecture/DQN_Dueling_DQN_Architecture.md
A standalone document that explains:
- The DQN architecture (input → hidden layers → Q-head) with shapes.
- The Dueling DQN architecture (shared trunk → V(s) stream + A(s,a) stream →
  combine) with the aggregation formula.
- Target network, replay buffer, and the training loop.
- Why Dueling helps (decouples state-value from action-advantage).
- Diagrams (ASCII or image) of both networks.

### 4.3 docs/concepts/Learning_Concepts.md
A glossary / learning aid covering, at minimum:
- MDP, state, action, reward, return, discount factor γ.
- Policy, value function V(s), action-value Q(s,a), Bellman equation.
- On-policy vs off-policy, exploration vs exploitation, ε-greedy.
- Experience replay, target network, TD error, Huber loss.
- Overestimation bias, Double DQN, Dueling DQN, Prioritized Replay.
- Trading-specific terms: OHLCV, Sharpe ratio, max drawdown, slippage,
  transaction cost, RSI, MACD, EMA, Bollinger bands.

Each entry: 2–6 sentences, plain language, with a small example where useful.

---

## 5. PRDs and Tasks (binding)

The `docs/prd/` folder MUST contain three PRDs:

1. **PRD_1_Data_Acquisition.md** — yfinance fetch, ApiGatekeeper, 3-tier cache
   (Parquet → live → CSV), feature engineering (8 base + 2 portfolio features),
   sliding windows `(N, 30, 10)`, 80/20 chronological split.
2. **PRD_2_Dueling_DQN_Training_and_Backtest.md** — Conv1D body, V/A streams,
   Wang-2016 combine `Q = V + (A − A.mean(-1))`, long-only trading env, replay
   buffer, target network, ε-greedy, runtime training (no pretrained bundling),
   backtest metrics, inference (BUY/SELL/HOLD + Vscore + reasoning + 20-bar
   future overlay).
3. **PRD_3_PyQt6_UI.md** — Desktop dashboard matching the screenshots in
   `UI_Requirements/`: control bar with sequential button enable, candlestick
   chart with cyan dashed future-overlay, action gauge + telemetry +
   reasoning right panel, QThread workers, dark theme.

For **each** PRD there MUST be a sibling `*_Tasks.json` file containing
**at least 200 unique tasks**, with no duplicates within the file.

### 5.1 Tasks.json schema
```json
{
  "prd": "PRD_01_Backend",
  "version": "1.0.0",
  "tasks": [
    {
      "id": "B-001",
      "title": "Create src/backend package layout",
      "description": "Add __init__.py and submodule folders.",
      "category": "setup",
      "priority": "high",
      "estimate_hours": 0.5,
      "dependencies": [],
      "acceptance_criteria": [
        "Folders exist",
        "Imports succeed"
      ]
    }
  ]
}
```

Rules:
- `id` is unique per file; prefix `D-` (PRD 1, Data), `M-` (PRD 2, Model/training), `U-` (PRD 3, UI).
- No two tasks share the same `title` or the same `description` within a file.
- `category` ∈ {setup, data, env, model, training, backtest, inference,
  telemetry, ui, threading, styling, testing, ci, docs, perf, packaging}.
- `priority` ∈ {high, medium, low}.
- `dependencies` references other task ids in the same file.

---

## 6. UI Requirements (from `UI_Requirements/` screenshots)

- Framework: **PyQt6**.
- Top control bar: Ticker input, Start date, End date, and four buttons —
  `Prepare Data`, `Train Model`, `Run Backtest`, `Predict Next`. Buttons must
  be enabled sequentially as prerequisites are met.
- Left panel: candlestick chart (green = Close ≥ Open, red = Close < Open).
- Right panel:
  - **Predicted Action gauge** — large label (BUY / SELL / HOLD / WAITING)
    plus a confidence progress bar (0–100%).
  - **System Telemetry** — Memory MB, CPU %, GPU %.
  - **Reasoning** — short text such as
    *"RSI is Oversold, MACD shows Bullish cross"*.
- Status bar (bottom): hardware device (CPU/CUDA), backend status, number of
  loaded models, progress messages.
- Long-running work (data fetch, training, backtest, inference) MUST run in
  `QThread` workers with signals; the UI thread never blocks.

---

## 6.1 Hardware & GPU Requirements (binding)

- **GPU is mandatory.** The SDK refuses to start without a CUDA-capable GPU
  and `torch.cuda.is_available() == True`. CPU fallback is **not supported**
  for model construction, training, backtest, or inference.
- **Reference target:** NVIDIA RTX 5080 (Blackwell, sm_120, 16 GB VRAM,
  driver ≥ 591.86).
- **PyTorch build:** must support sm_120. Stable wheels for CUDA 12.4
  (`cu124`) **do not** include Blackwell kernels and will fail with
  `"no kernel image is available for execution on the device"`. Install one of:
  - PyTorch ≥ 2.6 with CUDA 12.8 (`--index-url
    https://download.pytorch.org/whl/cu128`) once tagged stable, or
  - The PyTorch nightly with cu128 in the meantime:
    `pip install --pre torch --index-url
     https://download.pytorch.org/whl/nightly/cu128`.
- **Mixed precision (always on):** `torch.amp.autocast(device_type="cuda",
  dtype=torch.bfloat16)` for forward, `GradScaler` for backward. BF16 is
  preferred on Blackwell for numerical stability vs FP16.
- **CUDA performance flags:** `cudnn.benchmark=True`,
  `set_float32_matmul_precision("high")`, `torch.compile(mode="reduce-overhead")`
  on by default with a config-driven opt-out for debugging.
- **Telemetry:** UI displays GPU device name + utilization % + VRAM via
  `pynvml`; the status bar always reads `CUDA:0 ({GPU name})`.

---

## 7. Backend Requirements (summary)

- Data: yfinance fetch, OHLCV cache, technical indicators (RSI, MACD, EMA,
  Bollinger, ATR), normalization, train/val/test split.
- Environment: Gymnasium-style, discrete action space {HOLD, BUY, SELL},
  observation = window of features + position state, reward = portfolio Δ
  minus transaction cost.
- Models: `DQN` and `DuelingDQN` as separate classes (each ≤150 LOC), with
  shared MLP trunk utilities in a small helper module.
- Training: replay buffer (uniform; optional prioritized), target network
  with periodic hard/soft updates, ε-greedy schedule, Huber loss, gradient
  clipping, checkpointing.
- Backtest: replay model on held-out data; report total return, Sharpe,
  max drawdown, win rate.
- Inference: produce action, confidence (softmax over Q-values), and a
  rule-based reasoning string from the latest indicator values.
- Telemetry: `psutil` for CPU/memory; `pynvml` (or torch) for GPU usage.

---

## 8. Definition of Done

A change is "done" only when ALL of the following hold:

1. New/changed classes are ≤150 LOC and every function has a docstring.
2. `ruff`, `black --check`, and `mypy --strict src/backend/` pass.
3. Unit tests cover new behavior; `pytest -q` is green.
4. If the change affects the UI, it has been launched and exercised manually
   for the relevant golden path.
5. The corresponding `*_Tasks.json` entry is marked complete in commit/PR.
6. Public-facing behavior is documented in `README.md` or the relevant `docs/`
   file when it changes.

---

## 9. Non-Goals

- Real-money trading or broker integration.
- Live/streaming market data — historical OHLCV only.
- Multi-asset portfolio optimization — single ticker per session.
- Model serving over HTTP — desktop app only.

---

## 10. Reference Material

- Mnih et al., 2015 — *Human-level control through deep reinforcement learning*
  (original DQN paper).
- Wang et al., 2016 — *Dueling Network Architectures for Deep Reinforcement
  Learning*.
- Hasselt et al., 2016 — *Deep Reinforcement Learning with Double Q-learning*.
- Schaul et al., 2016 — *Prioritized Experience Replay*.
