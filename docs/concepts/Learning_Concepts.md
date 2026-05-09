# Learning Concepts — Glossary for the DQN Trader SDK

A plain-language glossary of every term a learner needs to understand the project, organized into RL fundamentals, DQN-specific concepts, and trading terms. Each entry is 2–6 sentences, with a small example where useful.

This document is a **learning aid**, not API documentation. For the architecture deep-dive see `docs/architecture/DQN_Dueling_DQN_Architecture.md`.

---

## Part A — Reinforcement Learning Fundamentals

### Markov Decision Process (MDP)
The mathematical scaffold for RL: a tuple `(S, A, P, R, γ)` where `S` is the set of states, `A` is the set of actions, `P(s' | s, a)` is the transition probability, `R(s, a)` is the reward function, and `γ ∈ [0, 1)` is the discount factor. **Markov** means the next state depends only on the current state and action — past history is irrelevant once the state is known. In our project, the "state" is a 30-step feature window plus the agent's current portfolio status; the Markov assumption is approximate but workable.

### State (`s`)
The information the agent observes at time `t`. In trading: a sliding window of OHLCV-derived features (RSI, MACD, etc.) over the last 30 days, plus the agent's current `position` and `unrealised_pnl`.

### Action (`a`)
What the agent can do. Here the action space is `Discrete(3)`: `{BUY=0, SELL=1, HOLD=2}` — long-only.

### Reward (`r`)
A scalar feedback signal returned by the environment after each step. We use `r_t = Δ(equity_t) / equity_{t−1} − fee`: the fractional change in portfolio equity, minus the transaction-cost fraction when a trade fired this step.

### Episode
A trajectory from `reset()` to `done`. In this project an episode is one pass through the training-split bar series.

### Return (`G_t`)
The discounted sum of future rewards: `G_t = r_{t+1} + γ·r_{t+2} + γ²·r_{t+3} + ...`. The agent's job is to maximize `E[G_t]`. With `γ = 0.99`, rewards 100 steps in the future are weighted at `0.99^100 ≈ 0.366`.

### Discount factor (`γ`)
A number in `[0, 1)` controlling how much the agent cares about future rewards. `γ = 0` makes the agent fully myopic; `γ → 1` makes it value the long term. Default in this project: `0.99`.

### Policy (`π`)
A function that maps states to actions. Deterministic policies pick exactly one action per state; stochastic policies pick from a distribution. ε-greedy is a stochastic policy that mixes "exploit (pick best Q)" with "explore (pick random)".

### Value function (`V(s)`)
The expected return starting from state `s` under policy `π`. Answers "how good is this state?"

### Action-value function (`Q(s, a)`)
The expected return starting from state `s`, **taking action `a`**, then following policy `π`. Answers "how good is this action in this state?" The relation: `V(s) = Σ_a π(a|s) · Q(s, a)`.

### Bellman equation
A recursive identity that the action-value function satisfies. The optimal Bellman equation:

```
Q*(s, a) = E[ r + γ · max_{a'} Q*(s', a') ]
```

Q-learning is the iterative algorithm that drives any Q-estimate toward this fixed point.

### On-policy vs off-policy
**On-policy** algorithms learn the value of the policy they are currently following (e.g., SARSA). **Off-policy** algorithms learn the value of a *different* policy than the one used to gather data — usually the optimal greedy policy. **Q-learning and DQN are off-policy**, which is what makes experience replay possible.

### Exploration vs exploitation
The fundamental trade-off: **exploit** to harvest reward from what you already know, or **explore** to discover possibly better strategies. Without exploration the agent gets stuck in local optima; with too much, it never converges. ε-greedy is the simplest knob.

### ε-greedy
With probability `ε` pick a uniform random action; otherwise pick `argmax_a Q(s, a)`. The schedule decays `ε` from 1.0 (pure exploration at start) to 0.05 (mostly exploitation at end) over the first 50% of training episodes.

---

## Part B — Deep Q-Networks

### Neural function approximation
Instead of a giant table `Q(s, a)`, use a neural network `Q(s, a; θ)` whose weights `θ` are trained to satisfy the Bellman equation. This makes RL work on high-dimensional state spaces (images, time-series windows) where a table would be infeasible.

### Experience replay
Save each transition `(s, a, r, s', done)` to a buffer. At each training step, sample a random mini-batch from the buffer instead of using the most recent transitions. This:
- **Breaks temporal correlations** in the data, which would otherwise destabilize gradient updates.
- **Reuses each transition many times** — much more sample-efficient than purely online learning.
- **Decouples the data-generating policy from the policy being trained** — i.e., it makes the algorithm off-policy.

In this project: uniform replay, capacity 100_000, transitions stored as `float16` on host RAM.

### Target network
A frozen copy `θ⁻` of the network. The TD target uses `θ⁻`:

```
y = r + γ · max_{a'} Q(s', a'; θ⁻)
```

Without it, the target moves every step (because `θ` is being trained to match its own moving target), which causes oscillation or divergence. We update `θ⁻` softly: `θ⁻ ← τ·θ + (1−τ)·θ⁻` with `τ = 0.005` every step.

### TD error
Temporal-difference error: `δ = y − Q(s, a; θ)`. The training loss minimizes a function of `δ` (Huber here).

### Huber loss (Smooth-L1)
A loss that is **quadratic** for small errors (`|δ| < 1`) and **linear** for large ones. Combines the precision of MSE near the optimum with the robustness of L1 against outlier targets. Standard in DQN since the original paper.

### Bootstrapping
Using your own current estimate to update itself: the TD target `r + γ · max_{a'} Q(s', a'; θ⁻)` includes `Q` itself. This is what makes RL different from supervised learning — labels are generated from the model's own predictions.

### Overestimation bias
`max_{a'} Q(s', a'; θ⁻)` systematically over-estimates the true max over actions when `Q` is noisy (the max of noisy estimates is biased upward). This bias compounds across updates and can derail training.

### Double DQN (van Hasselt et al., 2016)
Decouples action selection and evaluation in the TD target:

```
y = r + γ · Q(s', argmax_{a'} Q(s', a'; θ); θ⁻)
```

The online net picks the action; the target net evaluates it. Reduces overestimation. **Not implemented in this project** — listed as a natural extension.

### Dueling DQN (Wang et al., 2016)
Architectural change: the network has two heads, `V(s)` and `A(s, a)`, combined as `Q(s, a) = V(s) + (A(s, a) − mean_a A(s, ·))`. Sample-efficient when many states are insensitive to the action choice. **This is the model used in this project.** See `docs/architecture/DQN_Dueling_DQN_Architecture.md` §3.

### Prioritized Experience Replay (Schaul et al., 2016)
Sample transitions with probability proportional to a power of their TD-error magnitude (rare, surprising transitions are sampled more often). Improves sample efficiency at the cost of some bias (corrected with importance-sampling weights). **Stub interface present, default replay is uniform.**

### Mixed precision (AMP)
Run the forward pass in `bfloat16` (or `float16`) but keep the master weights and gradients in `float32`. Doubles throughput on modern GPUs (and triples on Blackwell tensor cores) without hurting accuracy when used correctly. We use `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` plus `torch.amp.GradScaler`.

### Why BF16 over FP16 on Blackwell?
BF16 has the same exponent range as FP32 (8-bit exponent) but a smaller mantissa (7 bits vs FP16's 10 bits + 5-bit exponent). The wider exponent range means BF16 doesn't underflow on small Q-values or gradients, which is a real failure mode for FP16 in RL. On sm_120 BF16 throughput is excellent.

---

## Part C — Trading Terms

### OHLCV
Five values per bar that summarize price action over a time interval:
- **Open** — first traded price.
- **High** — highest price.
- **Low** — lowest price.
- **Close** — last traded price.
- **Volume** — number of shares (or contracts) traded.

We use **daily** OHLCV (`interval="1d"`) for 10 years per ticker.

### Candlestick chart
A visual representation of OHLCV. Each bar is a "candle" with a thick body (Open–Close range) and thin wicks (Low–High range). The body is **green** when `Close ≥ Open` (bullish) and **red** when `Close < Open` (bearish). The UI uses pyqtgraph to render these.

### Log return
`log(Close_t / Close_{t-1})`. Preferred over simple percentage returns because log returns are time-additive and approximately normally distributed.

### RSI (Relative Strength Index)
Momentum oscillator on a 0–100 scale. Above 70 is "overbought"; below 30 is "oversold". We compute `rsi_14` (14-period). One of the 8 base features.

### MACD (Moving Average Convergence Divergence)
Difference between a 12-period and 26-period exponential moving average. The "MACD signal" is a 9-period EMA of MACD. The "MACD histogram" is `MACD − MACD_signal`. **Bullish cross** = MACD crosses above signal; **bearish cross** = below. We use all three (`macd`, `macd_signal`, `macd_hist`) as features and consume the cross signal in `inference/reasoning.py`.

### EMA (Exponential Moving Average)
Weighted moving average that gives more weight to recent prices: `EMA_t = α·Close_t + (1−α)·EMA_{t−1}`. MACD is built from EMAs.

### Bollinger Bands (and %B)
Three lines: a 20-period moving average plus/minus 2 standard deviations. **%B** is the Close's position within the bands: `(Close − Lower) / (Upper − Lower)`. `< 0.05` = at the lower band (potential support); `> 0.95` = at the upper band (potential resistance). Feature: `bb_pct`.

### VWAP (Volume-Weighted Average Price)
`Σ(Price × Volume) / Σ(Volume)` over a window. Used here as `vwap_dist = (Close − VWAP_20) / VWAP_20`, a measure of how far the current price is from the volume-weighted center.

### Volume z-score / spike
Z-score of the latest Volume relative to a rolling baseline. Volume `> 2σ` above the mean is a "volume spike" — used in the reasoning string when the latest bar is extreme.

### Slippage
The difference between the price you expect to get and the price you actually get. Negligible in our daily-bar paper-trading setup; we model it as the next bar's open and treat the spread as zero.

### Transaction cost
A per-trade fee, modeled as `0.05%` of the trade notional. Applied inside the environment when BUY or SELL fires; HOLD is free.

### Position
Whether the agent currently holds the asset. Long-only here: `+1` (long) or `0` (flat). Encoded into one of the two portfolio feature slots in the observation.

### Unrealised PnL
Mark-to-market profit/loss on an open position: `shares · (Close_t − entry_price)`. The other portfolio feature slot.

### Realised PnL
Profit/loss locked in once a position is closed.

### Equity / Net liquidation value
Total account value: `cash + shares · Close_t`. The reward is built from the change in equity.

### Total return
`equity_end / equity_start − 1` over the test split. Reported by the backtester.

### Sharpe ratio
Risk-adjusted return: `(mean_daily_return) / (std_daily_return) · √252` for annualization. `r_f = 0` here. Higher is better; > 1.0 is decent, > 2.0 is excellent for daily strategies.

### Max drawdown
Worst peak-to-trough drop on the equity curve, expressed as a fraction. `max_t (peak_t − equity_t) / peak_t`. A drawdown of 30% means the account fell 30% from a prior high; smaller is better.

### Win rate
Fraction of *closed trades* that were profitable. A 60% win rate doesn't necessarily mean a good strategy — average win size matters too — but it's a sanity check.

### Buy-and-hold baseline
Trivial strategy: buy at start of test split, hold until end. The trained agent should at minimum match (and ideally beat) this on total return; if it doesn't, the trainer logs a `"did not beat baseline"` diagnostic.

### Look-ahead leakage
The bug where information from the future is used to predict the present (e.g., scaling features using statistics computed over the test split). We avoid it by:
- Fitting the min-max scaler on the **train split only**.
- Computing the chronological 80/20 split point on the bar index and emitting windows separately for each split.
- Dropping windows that would cross the boundary.

---

## Part D — Project-specific terms

### Vscore
The confidence shown on the action gauge, in `[0, 100]`. Defined as `(maxQ − minQ_observed) / (maxQ_observed − minQ_observed) × 100`, clamped. The `minQ_observed`/`maxQ_observed` running stats come from the most recent backtest and live in the meta JSON.

### Reasoning string
A short, comma-joined human-readable explanation built from the latest indicator values (e.g., `"RSI Oversold (24.7), MACD Bullish cross"`). Generated by `inference/reasoning.py`. Falls back to `"No clear signal."`.

### Future overlay
20 projected future closes drawn on the chart in cyan dashes. Generated by stepping a naïve random-walk-around-last-close price model autoregressively through the trained policy. **Explicitly labeled "model belief, not forecast"** — it shows what the agent *would* do under one possible price path, not where the price will actually go.

### Checkpoint cache key
The triple `(ticker, start_date, end_date)`. Two runs with the same triple share the same cached `.pt`; differ in any field and a fresh training run is triggered.

### Suggestion ticker list
The `known_tickers` array in `config/setup.json`. **Convenience only** — these tickers do *not* skip the training step; they appear in the dropdown so the user doesn't have to type common symbols.

### ApiGatekeeper
The token-bucket + sliding-window rate limiter wrapping every `yfinance` call. Configured by `config/rate_limits.json`. Yahoo throttles aggressively; this is what keeps us from getting banned.

### Three-tier fetch chain
Parquet cache → live yfinance → CSV fallback. Implemented in `src/backend/data/data_loader.py`. Total failure raises `DataUnavailable`.
