# PRD ↔ Tasks Coverage Matrix

Traceability map from every numbered PRD section / acceptance criterion to the task IDs that implement and verify it. Generated during the coverage audit; re-check after any PRD change.

Conventions:
- `D-NNN` = task in `PRD_1_Data_Acquisition_Tasks.json`
- `M-NNN` = task in `PRD_2_Dueling_DQN_Training_and_Backtest_Tasks.json`
- `U-NNN` = task in `PRD_3_PyQt6_UI_Tasks.json`

---

## PRD 1 — Data Acquisition

### Requirements (§2)

| PRD Section | Requirement                                                | Tasks                                              |
|-------------|------------------------------------------------------------|----------------------------------------------------|
| §2.1        | yfinance daily OHLCV (interval='1d')                       | D-031, D-032                                       |
| §2.1        | Default range = last 10 years                              | D-206, D-207                                       |
| §2.1        | User override via Start/End date pickers                   | D-090, D-094, D-124                                |
| §2.1        | Required columns enforced (OHLCV)                          | D-033                                              |
| §2.2        | Suggested ticker list (10 specific tickers)                | D-005, D-088, D-175                                |
| §2.3        | Custom-ticker uppercased on entry                          | D-013, D-089, D-123                                |
| §2.3        | prepare_data runs full pipeline for custom ticker          | D-087, D-128, D-193                                |
| §2.3        | Train Model unlocked after Prepare; .pt + meta persisted   | (cross-PRD: M-128, M-070)                          |
| §2.4        | rate_limits.json schema (10/min, 100/hr, etc.)             | D-006, D-012                                       |
| §2.4        | Token-bucket + sliding-window counter                      | D-016 – D-022, D-026                               |
| §2.4        | All yfinance calls go through gatekeeper                   | D-023, D-040, D-210                                |
| §2.4        | RateLimitExceeded after retries exhausted                  | D-014, D-024, D-030                                |
| §2.5        | Tier 1 — Parquet cache                                     | D-036, D-047, D-052                                |
| §2.5        | Tier 2 — yfinance live through gatekeeper                  | D-048                                              |
| §2.5        | Tier 3 — CSV fallback                                      | D-041 – D-045, D-049, D-209                        |
| §2.5        | DataUnavailable when all tiers fail                        | D-013, D-053, D-137                                |
| §2.6        | log_return                                                 | D-055                                              |
| §2.6        | rsi_14                                                     | D-056                                              |
| §2.6        | macd / macd_signal / macd_hist                             | D-057                                              |
| §2.6        | bb_pct                                                     | D-058                                              |
| §2.6        | vwap_dist                                                  | D-059                                              |
| §2.6        | volume_norm                                                | D-060                                              |
| §2.6        | min-max scaler fit on train split only                     | D-061, D-068                                       |
| §2.6        | 2 portfolio slots default 0.0 offline                      | D-063, D-069                                       |
| §2.6        | FEATURES_COUNT = 10 constant                               | D-009, D-070                                       |
| §2.7        | Sliding window 30, stride 1, float32                       | D-071 – D-076                                      |
| §2.7        | Drop boundary windows                                      | D-073                                              |
| §2.8        | 80/20 chronological default                                | D-077 – D-081                                      |
| §2.8        | Alternative ratios via config                              | D-079, D-082, D-121                                |
| §2.9        | Drop first 33 warm-up bars                                 | D-064, D-067                                       |
| §2.10       | setup.json schema                                          | D-005, D-012, D-100, D-135                         |
| §2.11       | TradingSDK.prepare_data signature                          | D-086, D-087                                       |
| §2.11       | PreparedData dataclass                                     | D-083, D-122, D-174, D-195                         |
| §4          | requirements.txt pinned (cu128 PyTorch)                    | D-004, D-176, D-177, D-178                         |

### Acceptance Criteria (§3)

| AC# | Criterion                                                  | Tasks                                              |
|-----|------------------------------------------------------------|----------------------------------------------------|
| 1   | prepare_data warm cache <5 s, shape (*, 30, 10)            | D-091, D-092, D-108, D-075                         |
| 2   | Cold-fetch writes parquet                                  | D-039, D-208                                       |
| 3   | CSV fallback used; DataUnavailable when missing            | D-053, D-209, D-045                                |
| 4   | ApiGatekeeper enforces all four limits (12 in 60 s test)   | D-028, D-029, D-155, D-156                         |
| 5   | FEATURES_COUNT and WINDOW_SIZE enforced as constants       | D-070, D-074, D-195                                |
| 6   | Scaler fitted on training data only                        | D-068                                              |
| 7   | Custom-ticker flow end-to-end (e.g., AMD)                  | D-128, D-193                                       |
| 8   | 8 base features non-NaN after warm-up; 33-bar drop         | D-067, D-064                                       |

---

## PRD 2 — Dueling DQN

### Requirements (§2)

| PRD Section | Requirement                                                | Tasks                                              |
|-------------|------------------------------------------------------------|----------------------------------------------------|
| Preamble    | CudaUnavailable raised at SDK construction on CPU          | M-001, M-002, M-146                                |
| §2.1        | Gymnasium reset/step/render                                | M-015 – M-017, M-022                               |
| §2.1        | Observation overwrite of last 2 columns                    | M-018                                              |
| §2.1        | Action space Discrete(3) BUY/SELL/HOLD                     | M-015, M-022, M-148                                |
| §2.1        | BUY-from-flat → open long with all cash                    | M-010, M-208                                       |
| §2.1        | SELL-from-long → close long                                | M-011, M-209                                       |
| §2.1        | BUY-while-long no-op                                       | M-014, M-206                                       |
| §2.1        | SELL-while-flat no-op                                      | M-014, M-207                                       |
| §2.1        | Cash/PnL/portfolio_state tracked                           | M-009 – M-013                                      |
| §2.1        | Next-bar-open fill                                         | M-019                                              |
| §2.1        | 0.05% transaction cost configurable                        | M-020, M-154                                       |
| §2.1        | Termination on EoS or equity ≤ 0                           | M-021, M-149                                       |
| §2.2        | PnL Δ minus fee reward                                     | M-027, M-028, M-024                                |
| §2.2        | Strategy interface for alternative reward                  | M-027, M-029, M-030                                |
| §2.3        | Conv1D body: permute + 4 Conv1d blocks + GAP               | M-031 – M-037, M-167                               |
| §2.3        | Value stream Linear 64→128→1                               | M-040, M-043, M-045                                |
| §2.3        | Advantage stream Linear 64→128→3                           | M-040, M-043, M-045                                |
| §2.3        | _combine_streams Q = V + (A − A.mean)                      | M-041, M-042, M-134                                |
| §2.3        | Baseline DQN for educational comparison                    | M-038, M-039, M-169                                |
| §2.4        | device='cuda:0' throughout                                 | M-001 – M-008, M-185, M-186                        |
| §2.4        | Replay buffer 100_000, fp16 CPU, pinned mem                | M-046 – M-053, M-179                               |
| §2.4        | Target net soft τ=0.005 / hard mode                        | M-055 – M-059, M-078, M-151, M-152                 |
| §2.4        | ε-greedy linear 1.0→0.05                                   | M-060 – M-062                                      |
| §2.4        | Adam lr=1e-4                                               | M-077                                              |
| §2.4        | Smooth-L1 (Huber) loss                                     | M-075                                              |
| §2.4        | Grad clip ≤ 10                                             | M-076                                              |
| §2.4        | cuda_batch_size exposed                                    | M-073, M-213                                       |
| §2.4        | Episode budget configurable                                | M-079, M-215                                       |
| §2.4        | AMP autocast bf16 + GradScaler                             | M-006, M-007, M-143, M-144, M-190                  |
| §2.4        | cudnn.benchmark + TF32 + torch.compile                     | M-004, M-005, M-008, M-145, M-195                  |
| §2.4        | Determinism: seeds recorded                                | M-082, M-083, M-161                                |
| §2.4        | Checkpoint cache by (ticker, start, end)                   | M-063 – M-069, M-128                               |
| §2.4        | Save state_dict on CPU; reload onto cuda                   | M-064, M-211                                       |
| §2.4        | VRAM logged every 100 steps                                | M-081, M-147                                       |
| §2.4        | Save layout: .pt + meta json                               | M-070, M-162, M-163                                |
| §2.5        | Backtest ε=0 inference_mode + autocast                     | M-095, M-096, M-214                                |
| §2.5        | Records equity, actions, q_values                          | M-097                                              |
| §2.5        | Total Return / Sharpe / MDD / Win rate                     | M-089 – M-094                                      |
| §2.5        | Buy-and-Hold baseline diagnostic                           | M-098, M-099                                       |
| §2.5        | BacktestResult dataclass                                   | M-097, M-199                                       |
| §2.6        | predict_next inference_mode + autocast                     | M-122, M-123, M-214                                |
| §2.6        | action argmax                                              | M-122, M-124                                       |
| §2.6        | vscore max-Q normalized                                    | M-103 – M-107, M-210                               |
| §2.6        | Reasoning RSI/MACD/BB/Volume + fallback                    | M-108 – M-114, M-138                               |
| §2.6        | future_overlay 20-bar projection                           | M-115 – M-120, M-212                               |

### Acceptance Criteria (§3)

| AC# | Criterion                                                  | Tasks                                              |
|-----|------------------------------------------------------------|----------------------------------------------------|
| 1   | DuelingDQN.forward returns (B,3); combine identity         | M-042, M-043                                       |
| 2   | <5 s/episode AAPL; 200 ep <15 min                          | M-084, M-085                                       |
| 3   | CudaUnavailable on CPU machine                             | M-001, M-146, M-141, M-142                         |
| 4   | Beats buy-and-hold OR diagnostic                           | M-098, M-099                                       |
| 5   | BacktestResult non-NaN                                     | M-094, M-101, M-199                                |
| 6   | predict_next valid action / Vscore / reasoning             | M-122, M-124, M-125, M-126                         |
| 7   | Future overlay starts at last close, length 20             | M-119, M-120, M-212                                |
| 8   | Unit tests + @gpu marker                                   | M-051, M-058, M-061, M-042, M-068, M-141           |
| 9   | Cache hit / force_retrain bypass                           | M-068, M-069                                       |
| 10  | VRAM <4 GB @ batch=64; <12 GB @ batch=256                  | M-086, M-087                                       |

---

## PRD 3 — PyQt6 UI

### Requirements (§2)

| PRD Section | Requirement                                                | Tasks                                              |
|-------------|------------------------------------------------------------|----------------------------------------------------|
| §2.1        | Ticker QComboBox from known_tickers                        | U-012, U-213                                       |
| §2.1        | Custom ticker QLineEdit (uppercase) overrides dropdown     | U-013, U-014, U-027                                |
| §2.1        | Start/End QDateEdit (default 10y)                          | U-015, U-016                                       |
| §2.1        | Four action buttons in correct order                       | U-017 – U-020, U-209                               |
| §2.1        | Sequential button enable rules                             | U-021, U-026, U-030, U-122, U-123                  |
| §2.1        | Train short-circuits with 'loaded cached model'            | U-138, U-211                                       |
| §2.2        | pyqtgraph custom candle item                               | U-031, U-032                                       |
| §2.2        | Bullish green / bearish red                                | U-003, U-050                                       |
| §2.2        | Black bg, faint grey grid                                  | U-033, U-034                                       |
| §2.2        | Hover crosshair + OHLC tooltip                             | U-036, U-051, U-052                                |
| §2.2        | Future overlay cyan dashed                                 | U-037, U-042                                       |
| §2.2        | Optional action-change markers                             | U-206, U-207                                       |
| §2.2        | Cleared on ticker / date change                            | U-038, U-043, U-133, U-134                         |
| §2.3.1      | Action gauge: WAITING grey → BUY/SELL/HOLD colors          | U-056 – U-061                                      |
| §2.3.1      | Vscore drives QProgressBar 0–100                           | U-005, U-059, U-062                                |
| §2.3.2      | Telemetry Memory/CPU/GPU updated 1 Hz                      | U-066 – U-075, U-117 – U-120                       |
| §2.3.2      | GPU mandatory; show name + util + VRAM via pynvml          | U-067, U-068, U-069, U-115, U-214                  |
| §2.3.3      | Reasoning panel placeholder + set_text                     | U-076 – U-081                                      |
| §2.4        | Status bar: device segment 'CUDA:0 (...)'                  | U-083                                              |
| §2.4        | Backend state (Ready/Fetching/etc.)                        | U-084, U-090                                       |
| §2.4        | Loaded models count                                        | U-085, U-092                                       |
| §2.4        | Progress message segment                                   | U-086, U-088, U-211, U-212                         |
| §2.4        | Spinner/progress bar during long ops                       | U-087, U-091                                       |
| §2.4        | Status bar segment order canonical                         | U-210                                              |
| §2.5        | QThread workers with start/progress/message/finished/error | U-094 – U-117, U-095, U-101, U-108, U-111         |
| §2.5        | Cancellable via thread-safe flag                           | U-097, U-105, U-106, U-139, U-187, U-188           |
| §2.5        | No QObject mutated off UI thread (pytest-qt verified)      | U-164, U-165, U-166                                |
| §2.6        | Memory via psutil RSS                                      | U-114                                              |
| §2.6        | CPU via psutil cpu_percent                                 | U-114                                              |
| §2.6        | GPU via pynvml (name/util/mem)                             | U-115, U-214                                       |
| §2.6        | torch.cuda.max_memory_allocated process-local              | U-116                                              |
| §2.6        | Startup self-check (CUDA + pynvml ≥1)                      | U-150, U-151, U-156, U-157                         |
| §2.7        | Reasoning string built by SDK, consumed verbatim           | U-078, M-108                                       |
| §2.8        | Future overlay cyan dashed; cleared on change              | U-037, U-038, U-185                                |
| §2.8        | 'Model belief — not a forecast' caption                    | U-039, U-054                                       |
| §2.9        | Dark theme via dark_theme.qss + colors.py                  | U-002, U-003, U-008, U-158                         |
| §2.10       | Toast on worker error; status bar Error                    | U-089, U-132                                       |
| §2.10       | Inline validation on bad inputs                            | U-022, U-023, U-028, U-029                         |
| §2.11       | python -m src.ui.app entry                                 | U-149, U-155                                       |
| §2.11       | CUDA self-check at startup                                 | U-150, U-156, U-215                                |

### Acceptance Criteria (§3)

| AC# | Criterion                                                  | Tasks                                              |
|-----|------------------------------------------------------------|----------------------------------------------------|
| 1   | Default state matches screenshot 1                         | U-148, U-208, U-067                                |
| 2   | Prepare populates chart in ~5 s; UI not frozen             | U-128, U-119                                       |
| 3   | Both flow types walk all four buttons                      | U-135, U-138, U-211                                |
| 4   | Predict updates gauge / reasoning / overlay                | U-131, U-180                                       |
| 5   | Telemetry ≥ 1 Hz during training                           | U-119, U-118                                       |
| 6   | Cancel within 2 s; consistent state                        | U-105, U-106, U-139, U-146                         |
| 7   | No off-thread QObject mutations                            | U-164, U-165, U-166                                |
| 8   | CPU-only fatal dialog + exit non-zero                      | U-150, U-156, U-215                                |

---

## Cross-PRD Coverage

| Cross-cutting concern                  | Tasks                                                    |
|----------------------------------------|----------------------------------------------------------|
| GPU/CUDA hard requirement              | M-001, M-002, M-146, U-150, U-151, U-156, U-157, U-215   |
| BF16 AMP everywhere                    | M-006, M-007, M-143, M-144, M-190, M-191, M-192          |
| Checkpoint cache by (ticker,start,end) | M-063 – M-069, M-128, U-138, U-211                       |
| Status bar progress format             | U-088, U-211, U-212                                      |
| Backend↔UI dependency direction one-way| D-199, U-195, U-196                                      |
| LOC ≤150 per class                     | D-204, M-168, U-189                                      |
| pytest markers (gpu / network / slow)  | D-003, D-037, M-141, M-142, M-160                        |

---

## Audit Status

- **PRD 1**: 210 tasks, 100% requirement coverage, 8/8 acceptance criteria covered.
- **PRD 2**: 215 tasks, 100% requirement coverage, 10/10 acceptance criteria covered.
- **PRD 3**: 215 tasks, 100% requirement coverage, 8/8 acceptance criteria covered.

Run `python scripts/validate_tasks.py` to re-check uniqueness and the 200-task minimum after any change.
