# FINAL PRD (Codex-Ready) — S&P 500 RL Portfolio Agent + Dashboard (V1)

> **Goal:** A fully specified Product Requirements Document (PRD) suitable to hand to Codex for implementation with *no ambiguous choices left*.

---

## 0) Fixed Decisions Summary

- **Universe:** Point-in-time S&P 500 membership (**WRDS/CRSP**)
- **Rebalance:** Monthly
- **Benchmark:** SPY adjusted close (proxy for total return), from CRSP if available, else consistent provider
- **Eligible subset:** Top **N=450** by liquidity proxy at each decision date
- **Action:** Score each eligible name → **Top-K (K=50)** → equal weight → hard constraint projection
- **Hard constraints:** max **75%** in any **GICS** sector; max **5%** per name; long-only; budget ≤ 1 with cash residual allowed
- **Costs:** 10 bps one-way on traded notional; sensitivity runs at 1/5/25 bps
- **Delisting penalty:** 200 bps applied on liquidation notional at last available price
- **RL algorithm:** PPO (actor–critic) with fully defined NN architecture + PPO hyperparams below
- **Evaluation:** Walk-forward folds, sealed test, **5 seeds** minimum, baselines run with same simulator + constraints + costs
- **Dashboard:** Required, implemented in **Streamlit** (fixed for V1)

---

## 1) Data Acquisition (Single Provider, Simple)

### 1.1 Canonical source
- **WRDS/CRSP only** for V1.

### 1.2 Required datasets (outputs stored locally)
Create these local parquet/CSV tables after pulling from WRDS:

1) `membership_intervals.parquet`
- `permno` (int)
- `start_date` (date, inclusive)
- `end_date` (date, inclusive; if active use max date)

2) `prices_daily.parquet`
- `date` (date)
- `permno` (int)
- `adj_close` (float)
- `volume` (float)
- optional: `adj_open`, `adj_high`, `adj_low` (not required for V1)

3) `sectors.parquet`
- `permno` (int)
- `sector` (string, one of 11 GICS sector names)
- If missing → `"Unknown"`
- If sector history not available: freeze sector at **earliest available** label date

4) `benchmark_daily.parquet`
- `date` (date)
- `spy_adj_close` (float)

### 1.3 Data versioning (mandatory)
Create `data_version_id` as a hash of:
- date pulled + row counts + min/max dates for each table

Store `data_version_id` in every run’s `config.json`.

---

## 2) Simulator Specification (Deterministic)

### 2.1 Monthly timing (locked)
For month `m`:
- **Decision timestamp:** close of last trading day of month `m-1`
- **Execution timestamp:** close of first trading day of month `m`
- **Return measurement:** execution close `m` → execution close `m+1` (close-to-close)

### 2.2 Universe snapshot
At decision time, base universe = all `permno` where membership interval contains decision date.

### 2.3 Liquidity proxy + eligible subset (locked)
Liquidity proxy at decision date:
- trailing **63 trading days** average of `adj_close * volume` (dollar volume)

Eligible subset:
- from base universe, remove names missing required history for features or required execution/next execution price
- sort by liquidity proxy desc
- take top **N=450** (or fewer if insufficient; log count)

### 2.4 Delisting and missing data (locked)
If a held asset loses pricing during holding interval:
- liquidate at last available `adj_close`
- apply delisting penalty: **200 bps** × liquidation notional
- proceeds become cash until next rebalance
- log event in `events_log.csv`

If missing feature inputs or required execution/measurement price:
- asset is **ineligible** that month

### 2.5 Turnover + costs (locked)
Let weights be on eligible assets plus cash.

Turnover:
\[
\text{turnover}_t = \frac{1}{2}\sum_i \left|w_{i,t} - w_{i,t-1}\right|
\]

Trading cost:
\[
\text{cost}_t = c \cdot \sum_i \left|w_{i,t} - w_{i,t-1}\right|
\]
where default \(c=0.001\) (10 bps)

---

## 3) Features (Locked)

All features computed from daily data up to decision date, then converted to monthly snapshot.

### 3.1 Per-stock features (exact list)
For each eligible stock `i`, compute:

1. `ret_1m` = return from `t-21` to `t` (21 trading days)
2. `ret_3m` = `t-63` to `t`
3. `ret_6m` = `t-126` to `t`
4. `ret_12m` = `t-252` to `t`
5. `vol_3m` = stdev of daily returns over last 63 days
6. `vol_6m` = stdev over last 126 days
7. `ma_ratio_3_12` = MA(63)/MA(252) using `adj_close`
8. `volume_z_3m` = z-score of daily volume over last 63 days (z computed within stock)

### 3.2 Cross-section normalization (required)
Convert each feature to cross-sectional percentiles across the eligible set at time `t`:
- `pct_<feature>` in [0,1]
- use average ranking for ties

### 3.3 Market context features (exact list)
Computed from SPY:

1. `spy_ret_1m` (21d)
2. `spy_ret_3m` (63d)
3. `spy_vol_3m` (63d daily returns stdev)
4. `breadth_3m` = fraction of eligible stocks with `ret_3m > 0`

### 3.4 Final model inputs
- Stock matrix \(X \in \mathbb{R}^{450 \times F}\), with **F=8** (the 8 percentile features)
- Context vector \(c \in \mathbb{R}^{G}\), with **G=4**
- Previous weights vector \(w_{t-1} \in \mathbb{R}^{450}\) (**required input**)

If eligible set < 450:
- pad to 450 with zeros and a `mask` vector (1 for real, 0 for padded). Mask is required.

---

## 4) Portfolio Construction (Locked)

### 4.1 Action
Actor outputs a score \(s_i\) per eligible asset, masked for padding.

### 4.2 Selection and raw weights
- Select top **K=50** scores among real assets only
- Raw weights: \(w_i^{raw} = 1/50\) for selected assets, else 0

### 4.3 Hard constraint projection (locked algorithm)
Constraints:
- long-only
- name cap = 0.05
- sector cap = 0.75
- budget ≤ 1, remainder cash

Projection constants:
- `max_iters=50`, `tol=1e-10`

Projection loop order (**must match exactly**):
1. non-negativity, normalize if sum > 1
2. name-cap water-filling
3. sector-cap scaling
4. redistribute removed mass to eligible receivers
5. repeat 2–4 until stable or max iters

If max iters hit → leftover to cash + log `projection_max_iter_reached=1`

Receivers for redistribution:
- only real assets, not name-capped
- for sector redistribution: only in non-violating sectors

---

## 5) Reward (Locked)

Definitions:
- portfolio monthly return \(R_{p,t}\) net of costs
- benchmark monthly return \(R_{b,t}\)
- active return \(AR_t = R_{p,t} - R_{b,t}\)

EWMA tracking error:
- \(\beta = 0.94\)
- \(v_t = \beta v_{t-1} + (1-\beta)AR_t^2\)
- \(TE_t = \sqrt{v_t}\)

Drawdown:
- equity curve \(E_t\)
- peak \(P_t\)
- \(DD_t = 1 - E_t/P_t\)
- \(\Delta DD_t = \max(0, DD_t - DD_{t-1})\)

Reward:
\[
r_t =
(\log(1+R_{p,t}) - \log(1+R_{b,t}))
- \lambda_{tc}\cdot \text{turnover}_t
- \lambda_{te}\cdot TE_t
- \lambda_{dd}\cdot \Delta DD_t
\]

Locked defaults:
- `lambda_tc = 0.10`
- `lambda_te = 0.05`
- `lambda_dd = 0.20`

---

## 6) Neural Network Architecture (Fully Defined)

### 6.1 Inputs
- \(X: (B, 450, 8)\)
- \(w_{prev}: (B, 450, 1)\)
- \(c: (B, 4)\)
- `mask: (B, 450)` boolean

Concatenate per-asset input:
- \(z_i = [X_i, w_{prev,i}, c]\) → dimension **8 + 1 + 4 = 13**
(append `c` to each asset feature vector)

### 6.2 Shared per-asset encoder (shared trunk)
MLP with shared weights applied to each asset independently:
- Linear(13 → 128) + ReLU
- Linear(128 → 128) + ReLU

Output per asset: \(h_i \in \mathbb{R}^{128}\)

### 6.3 Masked mean pooling (market embedding)
- \(m = \text{mean}(h_i\ \text{over real assets})\) using mask
- \(m \in \mathbb{R}^{128}\)

### 6.4 Actor head (scores)
For each asset:
- concat \([h_i, m]\) → 256
- Linear(256 → 64) + ReLU
- Linear(64 → 1) → score \(s_i\)

Masked assets must get score = \(-\infty\) before top-K selection.

### 6.5 Critic head (value)
- Linear(128 → 128) + ReLU
- Linear(128 → 64) + ReLU
- Linear(64 → 1) → scalar \(V\)

### 6.6 Initialization and regularization (locked)
- Dropout: **OFF**
- LayerNorm: **OFF**
- Gradient clip norm: **0.5**

---

## 7) PPO Hyperparameters (Fully Defined)

- `optimizer = Adam`
- `lr = 3e-4`
- `gamma = 1.0`
- `gae_lambda = 0.95`
- `clip_range = 0.20`
- `entropy_coef = 0.01`
- `value_coef = 0.50`
- `max_grad_norm = 0.5`
- `num_envs = 32` (fallback 8 if needed; must be logged)
- `rollout_steps = 120`
- `num_epochs = 10`
- `minibatch_size = 256` (or nearest feasible; must be logged)
- `total_updates = 2000` (or early stop via validation)

### 7.1 Early stopping (locked)
Every 50 updates:
- evaluate on validation window (seed 0) using deterministic policy
- track best validation **information ratio**
- if no improvement for 10 evals → stop

All hyperparams must be stored in `config.json`.

---

## 8) Evaluation (Fully Defined)

### 8.1 Walk-forward folds (locked)
- **Fold 1:** Train 2005–2014, Val 2015–2017, Test 2018–2019
- **Fold 2:** Train 2008–2017, Val 2018–2020, Test 2021–2022
- **Fold 3:** Train 2011–2020, Val 2021–2023, Test 2024–2025

If data coverage prevents exact splits, adjust minimally and log changes in `config.json`.

### 8.2 Seeds (locked)
- `seeds = [0,1,2,3,4]`

### 8.3 Baselines (locked and fair)
All baselines use the SAME:
- universe + eligibility filter
- timing + costs
- constraint projection

Baselines:

1) **Benchmark:** SPY

2) **Equal-weight eligible**
- equal-weight all eligible real assets each month (not Top-K)

3) **12-1 momentum Top-K (K=50)**
- momentum score = return from `t-252` to `t-21` (exclude last 1m)
- select Top-K, equal weight, then project

4) **Low-vol Top-K (K=50)**
- score = `vol_6m` ascending
- select Top-K, equal weight, then project

5) **Momentum+Vol filter**
- take Top 100 by 12-1 momentum
- from those, select 50 lowest `vol_6m`
- equal weight, then project

### 8.4 Robustness checks (locked)
- costs: 1/5/10/25 bps
- regime split:
  - high-vol months: top 30% of `spy_vol_3m`
  - low-vol months: bottom 30%
- bootstrap CI:
  - bootstrap monthly active returns 10,000 resamples → CI for active CAGR and IR

---

## 9) Run Artifacts and Folder Structure (Locked)

Each run writes to: `runs/<run_id>/`

Files:

- `config.json`
- `summary_metrics.json`
- `returns_monthly.csv` with columns:
  - `date, port_ret, bench_ret, active_ret, turnover, cost, equity_port, equity_bench`
- `weights_monthly.csv` with columns:
  - `date, permno, weight`
- `projection_log.csv` with columns:
  - `date, name_clips, sector_clips, clipped_mass_name, clipped_mass_sector, cash_weight, max_iters_hit`
- `events_log.csv` with columns:
  - `date, permno, event_type, details_json`
- `rebalance_detail/<YYYY-MM-DD>.parquet` with columns:
  - `permno, score, selected, w_raw, w_final, sector, clip_reason, delta_w`

Required identifiers in `config.json`:
- `run_id`
- `git_commit_hash`
- `data_version_id`
- `fold_id`

---

## 10) Dashboard (Locked Implementation)

### 10.1 Tech choice (locked)
- **Streamlit** at `dashboard/app.py`

### 10.2 Pages (locked)
1) **Experiments Index**
   - loads aggregated index table `runs_index.parquet`
   - filters: fold, cost, seed, K, N, lambdas, “guardrails pass-only”

2) **Run Detail**
   - KPI tiles + equity curve, active returns, drawdown, turnover/costs
   - sector exposure + top holdings
   - cost sensitivity panel

3) **Rebalance Drilldown**
   - select month; show ranked scores, selected Top-K, pre/post weights, clipping, turnover contributors

4) **Guardrails**
   - PASS/FAIL:
     - membership point-in-time
     - no lookahead
     - constraint violations (should be none)
     - missing price counts
     - delisting events and impact

---

## 11) Guardrails and Acceptance Tests (Locked)

A run is “valid for comparison” only if:
- membership point-in-time enabled = true
- no lookahead checks pass
- hard constraint violations = 0 (post-projection)
- execution timing matches spec

### Mandatory unit tests
1) Projection always produces:
   - all weights ≥ 0
   - sum(weights) ≤ 1 + 1e-8
   - max weight ≤ 0.05 + 1e-8
   - max sector sum ≤ 0.75 + 1e-8

2) Rebalance timing test:
   - decision = last trading day prior month close
   - execution = first trading day current month close

3) No lookahead:
   - features only use dates ≤ decision date

4) Delisting handling:
   - synthetic missing-price case triggers liquidation + penalty + cash

5) Top-K selection respects mask:
   - padded assets never selected

---

## 12) Implementation Constraints (Locked)

- Language: **Python 3.11+**
- DL framework: **PyTorch**
- RL: Stable-Baselines3 PPO permitted only if custom policy exactly matches architecture and semantics; otherwise implement PPO directly
- Storage: Parquet via pyarrow; CSV for summaries
- Determinism: set seeds for `random`, `numpy`, `torch`, and environment RNG

---

## 13) Codex Instruction (Paste with PRD)

**Implement exactly as specified.** Do not change defaults unless:
1) a config option is added, and
2) the choice is logged to `config.json`, and
3) tests still pass.

Build order:
1) data loaders + feature pipeline  
2) simulator + projection + logs  
3) baselines + evaluation harness  
4) PPO model + training + early stopping  
5) artifact writing  
6) dashboard  

