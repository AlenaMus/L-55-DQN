# ExperimentOptions — How to "Play" With Your Dueling DQN

This document is the curated playbook of dials you can turn to make the
trading agent behave differently and to *learn* from what happens. Treat the
system as a wind tunnel: change **one knob at a time**, run the full
**Prepare → Train → Backtest → Predict** cycle, and read the four backtest
metrics (Total Return, Sharpe, Max Drawdown, Win Rate) as your instruments.

Most knobs live in `config/setup.json` (PRD-1 §2.10, PRD-2 §2.4 hyperparams,
Architecture §5 "Training-loop knobs"). The UI itself only exposes ticker,
date range, and the four buttons (PRD-3 §2.1) — so most experiments are
config-driven.

---

## Lane 1 — Data: change what the agent *sees*

The data lane shapes the agent's world. If the input is wrong, no amount of
model tuning saves you.

| Dial | PRD ref | What it does | Metric impact | Suggested range |
|---|---|---|---|---|
| **Ticker** | PRD-1 §2.2 | Different regimes (NVDA trend vs. JPM mean-reversion vs. SPY ETF) reward different policies. | Total Return / Win Rate change strongly across tickers. | 10 suggested + one custom (e.g., AMD per AC-7) |
| **Date range** | PRD-1 §2.1 | Bull-only ranges (2015-2021) make the agent BUY-happy; volatile ranges (2018-2022) reward HOLD/SELL. | Sharpe and Max Drawdown move most. | 3y / 5y / 10y windows; also try 2019-09 → 2020-09 |
| **window_size = 30** | PRD-1 §2.7, §2.10 | Shorter window (10) → reactive to last-week patterns; longer (60) → trend-aware. | Win Rate and trade frequency. Too long → loses recency. | {10, 20, 30, 60}. The Conv1D + GAP trunk absorbs the shape change. |
| **Feature set (8 base)** | PRD-1 §2.6 | Drop MACD trio → loses momentum; drop RSI → loses mean-reversion. Identifies which features the agent actually uses. | Sharpe drops when a useful feature is removed. | Ablate one feature at a time — set its column to constant 0.5 post-scaling. |
| **Normalization** | PRD-1 §2.6, §2.8 | Switching from min-max to z-score changes the input distribution and often makes Conv1D filters initialize into a more useful regime. | Training stability; final Sharpe. | min-max (default) vs. z-score |
| **Train/test split ratio** | PRD-1 §2.8 / `setup.json["split"]` | More training data → better fit; smaller test → noisier metrics. | Stability of reported metrics. | 80/20 (default), 70/30, 90/10 |
| **Warm-up drop = 33** | PRD-1 §2.9 | Don't change unless you also remove MACD/RSI; too low and NaNs leak. | Silent failure if violated. | Leave alone unless ablating indicators. |

**Trap to avoid:** the scaler is **fit on the train split only** (PRD-1 §2.8,
AC-6). If you "improve" results by re-fitting on the full series, you've
created look-ahead leakage and the test numbers are fictional.

---

## Lane 2 — Environment & Reward: change what the agent *gets paid for*

This is the most underrated lane and where the most behavioral change per
dial happens. Reward shaping rewrites the agent's personality.

| Dial | PRD ref | What it does | Metric impact | Suggested range |
|---|---|---|---|---|
| **Transaction cost** (0.05% default) | PRD-2 §2.1 | Higher cost → trades less often; very high → pure HOLD. | Total Return, trade count, Win Rate. | {0.0%, 0.05%, 0.10%, 0.25%}. The last is realistic for retail. |
| **Reward formula** | PRD-2 §2.2 | The strategy interface lets you swap in Sharpe-shaped reward (`r = mean(ret) / std(ret)`) — agent learns smoother equity curves but trades less aggressively. | Sharpe rises, Total Return often falls. | default Δequity/equity vs. Sharpe-shaped vs. log-equity |
| **Action space** (3 actions, long-only) | PRD-2 §2.1 | The "BUY-while-long = no-op" rule is a free regularizer. If you change it to allow position scaling, the agent can pyramid into trends — much higher variance. | Max Drawdown grows fast. | Leave at 3 actions until everything else is tuned. |
| **Episode length / termination** | PRD-2 §2.1 | Truncating episodes mid-series reduces credit-assignment span — agent learns short-term tactics, not long holds. | Win Rate up, Total Return down. | full series (default), 252-bar (1y), 63-bar (1q) |
| **Bankrupt threshold** (equity ≤ 0) | PRD-2 §2.1 | Soft-bankrupt at e.g. 50% drawdown adds a hard penalty signal. | Max Drawdown improves, Total Return falls. | off (default), 50%, 30% |

**Mental model:** the reward function *is* the agent's value system. If it
always HOLDs, the reward is too sparse. If it churns, the fee is too low or
the reward over-weights raw PnL Δ over risk.

---

## Lane 3 — Model & Training: change *how* the agent learns

These are the classic RL knobs (Architecture §5, PRD-2 §2.4). They mostly
trade off speed-to-learn against final-policy quality.

| Dial | Default | What it does | Metric impact | Suggested range |
|---|---|---|---|---|
| **γ (discount)** | 0.99 | High γ → long-horizon planner (holds for trend). Low γ → myopic (scalps). | Trade frequency and average hold time. | {0.90, 0.95, 0.99, 0.995} |
| **Learning rate** | 1e-4 | Too high → loss oscillates and Q-values explode; too low → slow learning, agent stuck on HOLD. | Training loss curve shape. | {3e-5, 1e-4, 3e-4, 1e-3} |
| **Batch size** | 64 | Bigger batch → smoother gradients, more VRAM, faster wall-clock per epoch on Blackwell. | Training stability; AC-10 caps you under 12 GB at 256. | {32, 64, 128, 256} |
| **Replay capacity** | 100,000 | Smaller buffer → more recency bias (over-fits late regime). Larger → more diverse but staler. | Generalization to test split. | {10k, 50k, 100k, 200k} |
| **τ (soft target)** | 0.005 | Higher τ → target tracks online net faster, less stable but quicker to react. Hard updates every 1000 steps is the alternate path (PRD-2 §2.4). | Loss spikes / overestimation. | {0.001, 0.005, 0.02} or hard-1000 |
| **ε schedule** | 1.0 → 0.05 over first 50% episodes | Slower decay → more exploration → discovers diverse strategies. Faster decay → exploits early but may freeze on a poor local policy. | Strategy diversity in backtest. | decay over 25%, 50%, 75% of episodes; floor 0.01 vs 0.05 vs 0.10 |
| **Episode budget** | 200 | More episodes ≠ always better — overfits the train split. Watch for divergence between train return and test backtest. | Test Sharpe peaks then drops. | {50, 200, 500} with periodic backtest checkpoints |
| **Conv1D depth / width** | 10→32→32→64→64 (PRD-2 §2.3) | Wider trunk fits more features, risks overfit on a single ticker. Shallower is a good baseline check. | Training loss vs. test return gap. | smaller {16/16/32/32}, larger {32/64/64/128} |
| **V/A stream sizes** | 128 hidden | Bigger A-stream → more action-discrimination capacity, useful only if rewards differ a lot per action. | Action distribution in backtest. | hidden ∈ {64, 128, 256} |
| **Huber δ / grad-clip 10** | defaults | Lowering clip = gentler updates on outlier TD errors. | Training stability under volatile tickers. | clip ∈ {1, 5, 10}; Huber δ ∈ {1.0, 0.5} |
| **Double DQN, Prioritized Replay** | **NOT implemented** (Architecture §7) | Documented as intentional non-features. PER has only an interface stub. | — | Don't promise yourself these before you've extracted gains from the dials above. |

---

## A 5-Step Beginner Experiment Plan

Run each step as a clean cycle: **Prepare Data → Train Model → Run Backtest →
Predict Next**. Record the four metrics each time in a notebook or
spreadsheet. Change one thing per step.

1. **Establish baseline.** AAPL, last 5 years, all defaults. Note Total
   Return / Sharpe / Max DD / Win Rate. This is your zero-point. The
   checkpoint cache (PRD-2 §2.4) means re-running the same `(ticker, start, end)`
   is free — exploit it.
2. **Change the regime.** Same defaults, switch ticker to `JPM` (mean-reverting
   bank) and then `NVDA` (momentum). The same agent gets very different
   metrics — "the model" is really "the model + the data distribution."
3. **Halve transaction cost** (`0.05% → 0.025%` in `setup.json`). Retrain on
   the AAPL baseline. Agent should trade more often; Win Rate drops slightly
   while gross return rises.
4. **Stretch γ from 0.99 to 0.90.** Same AAPL baseline. Watch the agent
   become more myopic — usually more trades, lower Sharpe, sometimes higher
   gross return in trending periods.
5. **Slow ε-decay** so it takes 75% of episodes (instead of 50%) to reach
   0.05. Agent explores longer and often discovers a better policy on
   volatile tickers — but training takes longer to settle.

---

## Traps That Look Like Improvements

- **Re-fitting the scaler on full data** (PRD-1 §2.8 forbids this). Test
  Sharpe will jump magically — you've leaked future statistics into past
  observations.
- **Tuning hyperparameters using test-split metrics.** That makes the test
  split your *de facto* validation set; reported numbers become optimistic.
  PRDs spec only an 80/20 split — for honest tuning, carve a 70/15/15 via
  `config["split"]` (PRD-1 §2.8 says ratios are reversible) and reserve the
  last 15% as a sealed test.
- **Long training "looks better" because reward grows.** Episode reward is a
  *training-set* signal. The PRD-2 AC-4 diagnostic ("did not beat baseline")
  is your sanity check — always read it.
- **Vscore looks high → confidence is high.** Vscore is just normalized max-Q
  (Architecture §6, PRD-2 §2.6). Running min/max stats are re-estimated by
  the next backtest, so Vscore numbers are not comparable across runs.
  Treat Vscore as a within-run signal, not absolute confidence.
- **The 20-bar future overlay "predicts" the move.** Architecture §6 and
  PRD-3 §2.8 explicitly label this "model belief — not a forecast." It's an
  autoregressive random walk, not an oracle.
- **Survivorship bias by ticker choice.** All 10 suggested tickers
  (PRD-1 §2.2) are large-cap survivors. A policy that works on them may fail
  on a delisted name.

---

## Diagnostic Checklist — Symptoms → Likely Dial

| Symptom in backtest / predict | Likely cause | First dial to turn |
|---|---|---|
| Agent always HOLDs | ε floor too low, reward too sparse, fee too high | Raise ε floor to 0.10; halve fee; check reward magnitudes |
| Agent churns every bar (low Win Rate, near-zero return) | Fee too low, γ too low, or reward over-weights raw Δ | Raise fee to 0.10%; raise γ to 0.99 |
| Train reward rises, test return falls | Overfit — too many episodes or replay too small | Cut episodes; raise replay capacity; add ticker variety |
| Loss explodes / NaN | LR too high, grad-clip too loose, AMP-fp16 instability | Drop LR to 3e-5; clip to 5; use bf16 (default per PRD-2 §2.4) |
| Backtest beats baseline only on bull window | Survivorship/regime bias | Re-run on 2018-2022 or include a crash window |
| Vscore always near 100 | Backtest min/max collapsed | Re-train with slower ε decay; verify backtest covers full test split |
| Action gauge says BUY but reasoning is "No clear signal." | Indicators mid-range; agent learned a non-rule pattern | Expected — agent finding signal humans don't. Verify with a longer hold-out. |
| `"did not beat baseline"` warning (PRD-2 AC-4) | Undertrained or features insufficient | Add episodes; widen Conv1D; verify all 8 features present |
| Future overlay starts with a price gap from last close | Bug vs PRD-2 AC-7 | File a bug — overlay must begin at the last actual close. |

---

## The Three Most Important, Easy-to-Test Experiments

Of the dials above, three are uniquely valuable for a learner because each is
a **single config change** (no source edits), each produces a **dramatic and
predictable behavioral shift**, and each isolates a different lane. These are
the experiments formalized in **PRD 4 — Experiment Sweep**:

1. **Transaction Cost Sweep** (Lane 2: Environment / Reward).
   Sweep `env.transaction_cost ∈ {0.0%, 0.025%, 0.05%, 0.10%, 0.25%}` on a
   fixed AAPL 5-year baseline. Watch trade count collapse and Total Return
   bend as cost rises; isolate the cost threshold beyond which the agent
   degenerates to all-HOLD.

2. **Discount-Factor γ Sweep** (Lane 3: Model / Training).
   Sweep `training.gamma ∈ {0.85, 0.90, 0.95, 0.99, 0.995}` on the same
   baseline. Lower γ should produce a myopic, scalping agent; higher γ a
   patient holder. Compare average hold time and Sharpe.

3. **Ticker Regime Swap** (Lane 1: Data).
   Swap `data.ticker ∈ {AAPL, JPM, NVDA, SPY, KO}` on a fixed
   2018-01-01 → 2023-01-01 window (covers COVID volatility). The same model
   architecture + hyperparameters should produce visibly different policies
   per regime.

These three together cover the full data → environment → model triangle and
can all be run from the existing UI plus a tiny config edit. PRD 4 specifies
the runner harness, the per-run artifacts (config snapshot, equity curve CSV,
action histogram), and the final cross-experiment results summary that gets
saved under `docs/results/`.
