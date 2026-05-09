# PRD 4: Experiment Sweep — Transaction Cost, Discount Factor, Ticker Regime

## 1. Objective

Provide a small, reproducible **experiment harness** plus three concrete sweeps
that let a learner directly observe how the Dueling DQN trading agent reacts to
the most important and easy-to-test dials identified in
`docs/concepts/ExperimentOptions.md`. Every run must reuse the SDK pipeline
defined in PRD-1 and PRD-2 — **no new model variants, no new env logic** — only
config overrides applied through the existing `setup.json` schema.

The deliverable is twofold:
1. **Runnable code** (`experiments/runner.py` + per-experiment subcommands)
   that drives the existing SDK end-to-end (Prepare → Train → Backtest →
   Predict) per configuration value, captures all artifacts deterministically,
   and writes a single `experiments/runs.csv` results ledger.
2. **A results summary doc** under `docs/results/SUMMARY.md` plus one report
   per experiment (`docs/results/exp1_transaction_cost.md`,
   `docs/results/exp2_gamma.md`, `docs/results/exp3_ticker_regime.md`) that
   explains what changed in the agent's behavior and which metrics moved, with
   plots produced from the CSV.

This PRD does **not** introduce new RL features (Double DQN / PER are still
out of scope per Architecture §7). Every dial in scope is already exposed by
the existing PRDs.

## 2. Requirements

### 2.1 Experiment Harness (`src/backend/experiments/`)

- **`runner.py`** — CLI entry point with three subcommands: `cost-sweep`,
  `gamma-sweep`, `ticker-sweep`. Each subcommand walks a hard-coded grid (see
  §2.3–§2.5), invokes the SDK with `force_retrain=True`, and writes one row to
  `experiments/runs.csv` per grid point.
- **`run_record.py`** — `ExperimentRun` dataclass. Fields: `run_id` (config
  hash), `experiment` ∈ `{cost,gamma,ticker}`, `value` (the swept value),
  `ticker`, `start`, `end`, `seed`, `config_snapshot_path`, `total_return`,
  `sharpe`, `max_drawdown`, `win_rate`, `trade_count`, `avg_hold_bars`,
  `predict_action`, `predict_vscore`, `predict_reasoning`, `wall_clock_prepare`,
  `wall_clock_train`, `wall_clock_backtest`, `wall_clock_predict`, `peak_vram_mb`,
  `timestamp_utc`.
- **`grid.py`** — declarative grids and a `param_id(experiment, value) -> str`
  helper used in artifact filenames.
- **`reproducibility.py`** — single function `set_seed(seed: int)` calling
  `random.seed`, `numpy.random.seed`, `torch.manual_seed`,
  `torch.cuda.manual_seed_all`, and recording the seed in the run snapshot.
  Determinism caveats from PRD-2 §2.4 still apply (cudnn.benchmark + AMP).
- **`artifacts.py`** — saves per-run files under
  `experiments/{exp}/{value}/`:
  - `config.json` — the exact `setup.json` used for the run.
  - `equity_curve.csv` — one row per bar in the test split.
  - `actions.csv` — `(ts, action_id, q_value, vscore)` per bar.
  - `action_hist.png` — bar chart of action counts.
  - `meta.json` — wall-clock per phase and peak VRAM.
- **`reporting.py`** — `aggregate(experiment) -> pandas.DataFrame` reads all
  rows for one experiment from `runs.csv`, plus helpers
  `plot_metric_vs_value`, `plot_equity_overlay`, `plot_action_distribution`,
  `compute_monotonicity`, `compute_spearman`. All plots are saved to
  `docs/results/figures/`.

**File-size rule:** every class file ≤150 LOC per CLAUDE.md §3.1. Split into
collaborators if you exceed it.

### 2.2 Baseline (shared across all three experiments)

- Ticker: **AAPL** (used for cost and γ sweeps; varied for ticker sweep).
- Date range: **2018-01-01 → 2023-01-01** (covers a meaningful regime mix
  including the 2020 COVID crash).
- Window size: 30 (PRD-1 §2.7).
- Features: 8 base + 2 portfolio (PRD-1 §2.6).
- Episodes: 200 (PRD-2 §2.4).
- Batch size: 64.
- AMP dtype: `bf16`.
- Seed: **42** (one seed for primary results; smoke tests cover seed
  sensitivity).
- All other defaults from `config/setup.json` unmodified.

The baseline must be **the first run of every experiment** so the per-run
table has a calibration row. Re-running the baseline must reproduce its
metrics within the tolerance documented in §3 AC-9.

### 2.3 Experiment 1 — Transaction Cost Sweep

- **Sweep:** `env.transaction_cost ∈ {0.0, 0.00025, 0.0005, 0.0010, 0.0025}`
  i.e. `{0%, 0.025%, 0.05% (baseline), 0.10%, 0.25%}`.
- **Hypothesis:** trade count is monotonically non-increasing in cost; Total
  Return bends; at cost ≥ 0.25% the agent collapses to near-pure HOLD.
- **Captured per run:** the standard ExperimentRun fields plus
  `pct_hold_actions` and `pct_buy_sell_actions` (derived in `reporting.py`).
- **Plots required:** Total Return vs cost, Sharpe vs cost, Max DD vs cost,
  Win Rate vs cost, trade count vs cost, action distribution stacked bar,
  equity-curve overlay across all five values.
- **Report:** `docs/results/exp1_transaction_cost.md` written from a Jinja-
  free Markdown template in `reporting.py`. Must include the hypothesis,
  the table, the plots, the cost threshold at which the agent flipped to
  all-HOLD (or "did not flip"), and a 2–3 sentence narrative.

### 2.4 Experiment 2 — Discount Factor γ Sweep

- **Sweep:** `training.gamma ∈ {0.85, 0.90, 0.95, 0.99, 0.995}` (baseline =
  0.99).
- **Hypothesis:** higher γ → longer average hold time, smoother equity curve,
  better Sharpe; lower γ → more trades, lower hold time.
- **Captured per run:** standard fields plus `avg_hold_bars` and
  `q_value_l2_norm` at end-of-training (sanity check that γ → 1 doesn't blow
  up Q magnitudes).
- **Plots required:** Total Return vs γ, Sharpe vs γ, Max DD vs γ, Win Rate
  vs γ, average hold time vs γ, Q-norm vs γ, training-loss curve overlay
  across γ values.
- **Report:** `docs/results/exp2_gamma.md`.

### 2.5 Experiment 3 — Ticker Regime Swap

- **Sweep:** `data.ticker ∈ {AAPL, JPM, NVDA, SPY, KO}` on a fixed
  2018-01-01 → 2023-01-01 window. Rationale: AAPL = secular tech, JPM = bank
  / mean-reversion, NVDA = high-momentum tech, SPY = broad ETF (low idiosyn-
  cratic noise), KO = defensive low-vol consumer staple.
- **Hypothesis:** the same architecture + hyperparameters produces visibly
  different policies per regime; alpha vs Buy-and-Hold differs by ticker.
- **Captured per run:** standard fields plus `bah_total_return` (Buy-and-Hold
  benchmark on the test split), `alpha = total_return - bah_total_return`,
  `ticker_volatility` (annualized σ of daily returns on full series),
  `ticker_trend_slope` (linear-fit slope on log-close, full series).
- **Plots required:** Total Return per ticker, Sharpe per ticker, alpha vs
  ticker, action distribution per ticker, equity-curve overlay, σ vs ticker
  scatter, slope vs ticker scatter.
- **Report:** `docs/results/exp3_ticker_regime.md`.

### 2.6 Cross-Experiment Summary (`docs/results/SUMMARY.md`)

- One paragraph per experiment quoting its top finding.
- A unified "best/worst Total Return per experiment" table.
- A "diagnostic-checklist confirmed/refuted" section that revisits the
  symptom→dial table in `ExperimentOptions.md` and marks each row
  **confirmed**, **refuted**, or **not observed** based on the runs.
- A compute-budget summary (total wall-clock, total VRAM-hours).
- A REPRO line: the exact CLI command to reproduce all three experiments.

### 2.7 Determinism & Caching

- Every run sets seed = 42 and passes `force_retrain=True` to bypass the
  PRD-2 checkpoint cache (we WANT a fresh train per grid point).
- The runner refuses to start if `git status` is dirty (configurable via
  `--allow-dirty`) — the config snapshot must match the code state.
- Each run hashes `(config_snapshot, code_git_sha, seed)` to produce
  `run_id`; identical hashes are skipped unless `--force` is set.

### 2.8 UI Integration (optional, low priority)

- An "Experiments" menu may launch the runner subcommands in a `QThread`
  worker (PRD-3 §2.7) and stream stdout to the status bar. **Not required**
  for the PRD to be considered done — the CLI is the source of truth.

## 3. Acceptance Criteria

1. `python -m src.backend.experiments.runner cost-sweep` runs all 5 cost
   values end-to-end and writes 5 rows to `experiments/runs.csv` and 5
   directories under `experiments/cost/`.
2. `python -m src.backend.experiments.runner gamma-sweep` runs all 5 γ
   values end-to-end and writes 5 rows and 5 directories under
   `experiments/gamma/`.
3. `python -m src.backend.experiments.runner ticker-sweep` runs all 5
   tickers end-to-end and writes 5 rows and 5 directories under
   `experiments/ticker/`.
4. Each run row contains non-NaN values for all metric columns; the
   `predict_action` ∈ `{BUY, SELL, HOLD}`; the `predict_vscore` ∈ `[0, 100]`.
5. Each run directory contains `config.json`, `equity_curve.csv`,
   `actions.csv`, `action_hist.png`, and `meta.json`.
6. Each per-experiment report in `docs/results/` exists and contains every
   plot listed in §2.3–§2.5.
7. `docs/results/SUMMARY.md` exists and references all three reports.
8. Re-running `cost-sweep` with `--force` reproduces the runs.csv rows for
   `transaction_cost == 0.0005` (the baseline) within tolerance: total_return
   ±2%, Sharpe ±0.1, Max DD ±2%, Win Rate ±2%. (Tighter not feasible because
   PRD-2 §2.4 documents non-bitwise determinism under cudnn.benchmark + AMP.)
9. Total wall-clock for one full sweep is **≤ 90 minutes** on the RTX 5080
   reference rig (15 sweeps × ~5 minutes each). Documented in `meta.json`.
10. Peak VRAM during any sweep run stays below the 12 GB ceiling from
    PRD-2 AC-10.
11. `runs.csv` schema is stable: adding a new experiment must not break the
    existing schema (new columns appended only).
12. Smoke tests cover: cost-sweep with a 1-value mini-grid, gamma-sweep with
    a 1-value mini-grid, ticker-sweep with a 1-value mini-grid. All gated
    behind `@pytest.mark.gpu` and `@pytest.mark.slow`.

## 4. Files to Create

### Source

- `src/backend/experiments/__init__.py`
- `src/backend/experiments/runner.py`
- `src/backend/experiments/run_record.py`
- `src/backend/experiments/grid.py`
- `src/backend/experiments/reproducibility.py`
- `src/backend/experiments/artifacts.py`
- `src/backend/experiments/reporting.py`
- `src/backend/experiments/baseline.py`

### Tests

- `tests/backend/experiments/__init__.py`
- `tests/backend/experiments/test_grid.py`
- `tests/backend/experiments/test_run_record.py`
- `tests/backend/experiments/test_reproducibility.py`
- `tests/backend/experiments/test_artifacts.py`
- `tests/backend/experiments/test_reporting.py`
- `tests/backend/experiments/test_runner_cost_smoke.py`
- `tests/backend/experiments/test_runner_gamma_smoke.py`
- `tests/backend/experiments/test_runner_ticker_smoke.py`

### Output (created by runner, not committed source)

- `experiments/runs.csv`
- `experiments/cost/{0pct, 0p025pct, 0p05pct, 0p10pct, 0p25pct}/...`
- `experiments/gamma/{0p85, 0p90, 0p95, 0p99, 0p995}/...`
- `experiments/ticker/{AAPL, JPM, NVDA, SPY, KO}/...`
- `docs/results/exp1_transaction_cost.md`
- `docs/results/exp2_gamma.md`
- `docs/results/exp3_ticker_regime.md`
- `docs/results/SUMMARY.md`
- `docs/results/figures/*.png`

## 5. Out of Scope

- New RL algorithms (Double DQN, Prioritized Replay, Rainbow, n-step targets).
- New model architectures or feature additions.
- Multi-seed averaging beyond the smoke tests (single-seed is sufficient for
  the educational goal; multi-seed is a follow-up).
- Hyperparameter optimization frameworks (Optuna, Ray Tune).
- Live data — historical OHLCV only, per project non-goals.

## 6. Dependencies on Other PRDs

- PRD-1 (`PRD_1_Data_Acquisition`) — data pipeline must be fully implemented
  including the Parquet cache, since each grid point reuses cached data.
- PRD-2 (`PRD_2_Dueling_DQN_Training_and_Backtest`) — full training, backtest,
  and inference pipeline must work end-to-end before this PRD's runner can be
  exercised.
- PRD-3 (`PRD_3_PyQt6_UI`) — not required for the harness to work; the UI
  integration in §2.8 is optional.

## 7. Risks

- **Compute risk:** 15 trains × ~5 minutes ≈ 75 minutes minimum per full
  sweep. Mitigation: use the baseline checkpoint where possible (only when
  `force_retrain=False` and the swept dial does not affect training, which is
  rarely the case here — so this risk mostly cannot be mitigated and is
  accepted).
- **Non-determinism:** PRD-2 §2.4 documents that runs are not bitwise
  deterministic under cudnn.benchmark + AMP. Mitigation: tolerance bands in
  AC-8.
- **Survivorship bias:** all five tickers in §2.5 are large-cap survivors
  (PRD-1 §2.2). Mitigation: ExperimentOptions.md flags this trap explicitly;
  the report calls it out.
- **Look-ahead bias:** the scaler must remain train-fit (PRD-1 §2.8 AC-6).
  Mitigation: the runner asserts the scaler's `fit_window` matches the train
  split before calling the trainer; on mismatch the run aborts.
