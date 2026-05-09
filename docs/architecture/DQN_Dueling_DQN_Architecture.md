# DQN and Dueling DQN — Architecture Deep-Dive

This document is a self-contained explanation of the two model architectures used in the project. It is the primary reference for the `src/backend/models/` module.

Audience: a learner who has just finished an LSTM project and wants to understand how Deep Q-Networks (DQN) and the Dueling DQN variant work, why they exist, and how they map onto the code in this repo.

---

## 1. Recap — Q-Learning in One Page

Reinforcement learning works with an **agent** that interacts with an **environment** in discrete time steps:

```
state s_t  →  action a_t  →  reward r_{t+1} , next state s_{t+1}
```

The agent's job is to maximize the **expected discounted return**:

```
G_t = r_{t+1} + γ·r_{t+2} + γ²·r_{t+3} + ...    with    γ ∈ [0, 1)
```

A **policy** π(a|s) is a recipe for choosing actions in each state. The **action-value function** under a policy is

```
Q^π(s, a) = E[ G_t | s_t = s, a_t = a, π ]
```

The optimal policy follows from the optimal action-value function `Q*(s, a)` via the Bellman optimality equation:

```
Q*(s, a) = E[ r + γ · max_{a'} Q*(s', a') ]
```

**Q-learning** is the simplest off-policy algorithm that estimates `Q*` by repeatedly applying the temporal-difference (TD) update toward the right-hand side.

---

## 2. DQN — Deep Q-Network (Mnih et al., 2015)

DQN replaces the tabular `Q(s, a)` with a **neural network** `Q(s, a; θ)`.

### 2.1 Three key tricks
1. **Experience replay.** Store transitions `(s, a, r, s', done)` in a buffer; sample mini-batches uniformly. Breaks correlations between consecutive samples and lets each transition be learned from many times.
2. **Target network.** Keep a frozen copy `θ⁻` of the weights. Compute the TD target with `θ⁻` instead of `θ`, then sync `θ⁻ ← θ` periodically (or do a soft update `θ⁻ ← τ·θ + (1−τ)·θ⁻`). Stops the network from chasing its own tail.
3. **ε-greedy exploration.** With probability `ε` pick a uniform random action, else pick `argmax_a Q(s, a; θ)`. Decay `ε` over time so exploration fades into exploitation.

### 2.2 Loss
On a sampled mini-batch of size B:

```
y_i = r_i + γ · max_{a'} Q(s'_i, a'; θ⁻)         (target, no grad)
L(θ) = (1/B) · Σ_i Huber(Q(s_i, a_i; θ) − y_i)   (Huber == Smooth-L1)
```

Huber is preferred over MSE because it bounds the gradient on large TD errors → more stable training.

### 2.3 ASCII view of the standard DQN

```
input  s ─►┌──────────────┐                ┌──────────┐
           │   trunk      │  features ─►   │ Q-head   │ ─► Q(s, a₀)
           │  (Conv1D /   │  (B, F)        │ Linear   │ ─► Q(s, a₁)
           │   MLP / etc) │                │  → A     │ ─► ...
           └──────────────┘                └──────────┘   ─► Q(s, aₙ)
```

### 2.4 In this project (`src/backend/models/dqn.py`, baseline only)
- **Trunk:** Conv1D body shared with Dueling DQN (see §4).
- **Head:** `Linear(64 → 128) → ReLU → Linear(128 → 3)` producing `Q ∈ ℝ³`.
- This baseline is shipped strictly for educational comparison; the SDK wires the **Dueling** variant for training/backtest/inference.

---

## 3. Dueling DQN — Wang et al., 2016

### 3.1 The motivation
For many states, **the choice of action barely matters** (e.g., HOLD vs BUY when the market is moving sideways). In those states, what matters is the **state's value**, not the relative ranking of actions. Standard DQN forces one head to learn both pieces of information jointly, wasting capacity.

Dueling DQN factors `Q(s, a)` into two parts:
- **`V(s)`** — how good is being in state `s`, regardless of action.
- **`A(s, a)`** — relative advantage of action `a` over the average.

### 3.2 The combine formula

```
Q(s, a) = V(s) + ( A(s, a) − (1/|A|) · Σ_{a'} A(s, a') )
```

The mean-subtraction term **forces the advantage stream to have zero mean across actions**. Without it, `V` and `A` would be unidentifiable: any `c` could shift `V → V+c` and `A → A−c` without changing `Q`. The mean-subtraction is the standard form Wang et al. recommend; the alternative `max_a A` form is also valid but less stable.

In code:

```python
def _combine_streams(V: Tensor, A: Tensor) -> Tensor:
    """Q(s, a) = V(s) + (A(s, a) − mean_a A(s, ·))    (Wang et al., 2016)."""
    return V + (A - A.mean(dim=-1, keepdim=True))
```

### 3.3 ASCII view of the Dueling DQN

```
input  s ─►┌──────────────┐               ┌──────────────┐
           │   shared     │   features    │  V-stream    │ ─► V(s) ∈ ℝ
           │   trunk      │ ─► (B, 64) ─► │   Linear     │
           │  (Conv1D)    │               │   → ReLU     │
           │              │               │   → Linear 1 │
           └──────────────┘               └──────────────┘
                                          ┌──────────────┐
                                  ─►      │  A-stream    │ ─► A(s, ·) ∈ ℝ³
                                          │   Linear     │
                                          │   → ReLU     │
                                          │   → Linear 3 │
                                          └──────────────┘
                                                ▼
                              Q(s, a) = V(s) + (A(s, a) − mean_a A(s, ·))
```

### 3.4 Why dueling helps
- **Sample efficiency.** `V` is learned from *every* transition regardless of action — even when the agent picks HOLD, the value stream still updates.
- **Stable Q-magnitudes.** Decoupling `V` and `A` makes Q-values less noisy when the action choice is irrelevant.
- **Same loss, same training loop.** Dueling is a drop-in architectural change — replay buffer, target network, ε-greedy, Huber loss are unchanged.

---

## 4. Trunk — Conv1D Body Over `(30, 10)` Windows

The input to the network is a **30-step sliding window of 10-dimensional feature vectors** (8 technical-indicator features + 2 portfolio-state slots). Shape: `(batch, 30, 10)`.

We use a small **Conv1D** body to capture local temporal patterns:

```
input  (B, 30, 10)
   │      ── permute to channels-first ──►   (B, 10, 30)
   ▼
Conv1d(10 → 32, kernel=3, padding=1) → ReLU
Conv1d(32 → 32, kernel=3, padding=1) → ReLU
Conv1d(32 → 64, kernel=3, padding=1) → ReLU
Conv1d(64 → 64, kernel=3, padding=1) → ReLU
Global Avg Pool over time             ── (B, 64)
   ▼
   ── shared by V-stream and A-stream ──
```

**Why Conv1D vs LSTM or Dense?**
- **Dense flatten:** loses temporal order; weakest pedagogically.
- **LSTM:** preserves order well but sequential, harder to parallelize on GPU.
- **Conv1D:** captures local patterns (last few bars), highly parallel, fast on Blackwell. The user explicitly chose this in the planning round.

The trunk lives in `src/backend/models/nn_blocks.py` and is shared by both the baseline `DQN` and the production `DuelingDQN` so the contrast is purely in the heads.

---

## 5. Training Loop

```
initialize replay buffer R (uniform, capacity 100_000)
initialize Q-net Q(s, a; θ) on cuda:0
initialize target Q-net Q(s, a; θ⁻) ← copy of θ
for episode = 1 ... N_episodes:
    s ← env.reset()
    while not done:
        ε ← linear-decay schedule (1.0 → 0.05 over first 50% of episodes)
        a ← argmax_a Q(s, a; θ)        with prob (1 − ε)
            uniform random action       with prob ε
        s', r, done ← env.step(a)
        R.push((s, a, r, s', done))
        if |R| ≥ batch_size:
            sample B = 64 transitions from R
            move to cuda:0
            with autocast(bf16):
                y ← r + γ · max_a' Q(s', a'; θ⁻) · (1 − done)
                loss ← Huber(Q(s, a; θ) − y)
            scaler.scale(loss).backward()
            grad_clip(θ, 10.0)
            scaler.step(opt); scaler.update()
            θ⁻ ← τ·θ + (1 − τ)·θ⁻       (soft target update, τ = 0.005)
        s ← s'
    log episode return; if best, save checkpoint
```

Training-loop knobs (config/setup.json):
- `cuda_batch_size: 64` (raise to 256/512 to use the RTX 5080 better)
- `gamma: 0.99`
- `lr: 1e-4`
- `tau: 0.005`
- `eps_start / eps_end / eps_decay_episodes`
- `replay_capacity: 100_000`
- `amp_dtype: "bf16"` (preferred on Blackwell)

---

## 6. Inference and Vscore

After training, `predict_next(ticker, start, end)`:

1. Loads `models/{ticker}_{start}_{end}_dueling_dqn.pt` onto `cuda:0`.
2. Builds the most recent 30×10 window with the live portfolio-state slots.
3. Runs `with torch.inference_mode(), autocast(bf16):` and returns the Q-vector.
4. **Action** = `argmax_a Q(s, a)`.
5. **Vscore** = `(maxQ − minQ_observed) / (maxQ_observed − minQ_observed) × 100`, clamped to `[0, 100]`. The `minQ_observed`/`maxQ_observed` running stats are populated during the most recent backtest and persisted in `models/_meta/{...}_meta.json`.
6. **Reasoning** is a rule-based string from `inference/reasoning.py`, built from the latest indicator values (RSI, MACD, Bollinger %B, volume z-score).
7. **Future overlay** is a 20-step random-walk projection stepped autoregressively through the policy; clearly labeled "model belief, not forecast."

---

## 7. What's NOT in this repo (intentionally)

- **Double DQN** — would change the target to `y = r + γ · Q(s', argmax_{a'} Q(s', a'; θ); θ⁻)`. Reduces overestimation bias. Not implemented; documented in `docs/concepts/Learning_Concepts.md` as a natural extension.
- **Prioritized Experience Replay** — sample by TD-error magnitude. Stub in `replay_buffer.py` shows the interface; default is uniform.
- **Distributional / Rainbow DQN** — out of scope.
- **Real broker integration / live trading** — explicit non-goal.

---

## 8. File Map

| Concept                     | File                                                |
|-----------------------------|-----------------------------------------------------|
| Conv1D trunk                | `src/backend/models/nn_blocks.py`                   |
| Baseline DQN                | `src/backend/models/dqn.py`                         |
| **Dueling DQN**             | `src/backend/models/dueling_dqn.py`                 |
| Replay buffer               | `src/backend/training/replay_buffer.py`             |
| Target network update       | `src/backend/training/target_network.py`            |
| ε-decay schedule            | `src/backend/training/epsilon_schedule.py`          |
| Training loop               | `src/backend/training/trainer.py`                   |
| Checkpoint save/load        | `src/backend/training/checkpoint.py`                |
| Trading environment         | `src/backend/env/trading_env.py`                    |
| Reward function             | `src/backend/env/reward.py`                         |
| Backtest                    | `src/backend/backtest/backtester.py`                |
| Backtest metrics            | `src/backend/backtest/metrics.py`                   |
| Predictor (action + Vscore) | `src/backend/inference/predictor.py`                |
| Vscore running stats        | `src/backend/inference/vscore.py`                   |
| Reasoning text              | `src/backend/inference/reasoning.py`                |
| 20-bar future overlay       | `src/backend/inference/future_overlay.py`           |
