# Daily Frequency Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Switch the RL training loop from monthly to daily rebalancing with weekly feature caching, giving PPO 252 reward signals/year instead of 12.

**Architecture:** Generalize `MonthlyDecision` to `RebalanceDecision` supporting daily/weekly/monthly frequency. Feature snapshots are computed weekly (Monday) and cached for Tue-Fri. The simulator steps daily. LightGBM alpha targets shift from 1-month to 5-day forward returns.

**Tech Stack:** Python, pandas, numpy, PyTorch, LightGBM (existing stack — no new deps)

---

### Task 1: Generalize Calendar — `RebalanceDecision` + `build_daily_schedule()`

**Files:**
- Modify: `src/sp500_rl/calendar.py`

**Step 1: Add `RebalanceDecision` dataclass and `build_daily_schedule`**

```python
@dataclass(frozen=True)
class RebalanceDecision:
    """Generalized decision point — works for daily, weekly, or monthly."""
    decision_date: pd.Timestamp
    execution_date: pd.Timestamp
    next_execution_date: pd.Timestamp
    label: str
    feature_refresh: bool = True  # True on days when Alpha158 should recompute


# Keep MonthlyDecision as alias for backward compat
MonthlyDecision = RebalanceDecision


def build_daily_schedule(
    trading_dates: pd.Series,
    feature_refresh_day: int = 0,  # 0=Monday
) -> list[RebalanceDecision]:
    """
    Daily rebalance schedule.
    - decision: close of day T
    - execution: open of day T+1
    - return interval: close T -> close T+1
    - feature_refresh=True on `feature_refresh_day` (Monday by default)
    """
    dates = pd.to_datetime(trading_dates).dropna().drop_duplicates().sort_values().reset_index(drop=True)
    if len(dates) < 3:
        return []

    out: list[RebalanceDecision] = []
    for i in range(len(dates) - 1):
        decision_date = dates.iloc[i]
        execution_date = dates.iloc[i + 1]
        # next_execution_date = day after execution
        next_exec = dates.iloc[i + 2] if i + 2 < len(dates) else execution_date + pd.Timedelta(days=1)
        is_refresh = decision_date.dayofweek == feature_refresh_day
        out.append(RebalanceDecision(
            decision_date=decision_date,
            execution_date=execution_date,
            next_execution_date=next_exec,
            label=str(decision_date.date()),
            feature_refresh=(is_refresh or i == 0),  # Always refresh on first day
        ))
    return out
```

**Step 2: Update `build_monthly_schedule` to return `RebalanceDecision`**

Change the return type and constructor calls from `MonthlyDecision` to `RebalanceDecision` (with `feature_refresh=True` for all monthly).

**Step 3: Commit**
```bash
git add src/sp500_rl/calendar.py
git commit -m "feat: generalize calendar to support daily/weekly/monthly schedules"
```

---

### Task 2: Add frequency config fields

**Files:**
- Modify: `src/sp500_rl/config.py`

**Step 1: Add new fields to `RunConfig`**

```python
# After line ~150 (before store_rebalance_parquet)
rebalance_freq: str = "monthly"           # daily | weekly | monthly
feature_refresh_freq: str = "weekly"      # how often to recompute Alpha158 (daily | weekly)
annualization_factor: int = 12            # 12 for monthly, 252 for daily, 52 for weekly
```

**Step 2: Add validator to set annualization_factor from rebalance_freq**

```python
@model_validator(mode="after")
def set_annualization(self) -> "RunConfig":
    if self.rebalance_freq == "daily":
        object.__setattr__(self, "annualization_factor", 252)
    elif self.rebalance_freq == "weekly":
        object.__setattr__(self, "annualization_factor", 52)
    else:
        object.__setattr__(self, "annualization_factor", 12)
    return self
```

**Step 3: Commit**
```bash
git add src/sp500_rl/config.py
git commit -m "feat: add rebalance_freq and feature_refresh_freq config fields"
```

---

### Task 3: Feature store — daily schedule + weekly caching

**Files:**
- Modify: `src/sp500_rl/features.py`

**Step 1: Import new calendar functions**

Change import from:
```python
from .calendar import MonthlyDecision, build_monthly_schedule
```
To:
```python
from .calendar import RebalanceDecision, build_monthly_schedule, build_daily_schedule
```

**Step 2: Update `FeatureStore` type hint**

```python
class FeatureStore:
    schedule: list[RebalanceDecision]  # was list[MonthlyDecision]
```

**Step 3: Modify `build_feature_store()` to support daily schedule with weekly cache**

In `build_feature_store()`, after building the schedule:

```python
# Choose schedule based on config
if config.rebalance_freq == "daily":
    schedule = build_daily_schedule(trading_dates)
else:
    schedule = build_monthly_schedule(trading_dates)
```

For feature caching, add logic that reuses the previous snapshot's features when `decision.feature_refresh == False`:

```python
last_full_snapshot = None
for decision in schedule_in_range:
    if decision.feature_refresh or last_full_snapshot is None:
        # Full feature computation (existing code)
        snapshot = _build_snapshot(decision, ...)
        last_full_snapshot = snapshot
    else:
        # Cache hit: clone previous features, update only price-derived fields
        snapshot = _clone_snapshot_with_updated_prices(
            last_full_snapshot, decision, price_data
        )
    snapshots.append(snapshot)
```

**Step 4: Implement `_clone_snapshot_with_updated_prices()`**

New helper that copies the Alpha158/LightGBM features from the cached snapshot but updates:
- `decision_date`, `execution_date`, `next_execution_date`
- Daily return (close-to-close)
- Position state features (updated by simulator, not here)

```python
def _clone_snapshot_with_updated_prices(
    base: FeatureSnapshot,
    decision: RebalanceDecision,
    price_data: dict[int, pd.DataFrame],
) -> FeatureSnapshot:
    """Reuse base features, update dates and price-derived fields only."""
    return FeatureSnapshot(
        x=base.x.copy(),  # Alpha158 features — cached
        seq_x=base.seq_x,  # sequence features — cached (or update if needed)
        permnos=base.permnos,
        sectors=base.sectors,
        eligible_count=base.eligible_count,
        decision_date=decision.decision_date,
        execution_date=decision.execution_date,
        next_execution_date=decision.next_execution_date,
        aux_target=base.aux_target,  # Will be stale but acceptable for non-refresh days
        aux_target_3m=base.aux_target_3m,
        aux_target_vol=base.aux_target_vol,
        context_x=base.context_x,  # Macro context — update weekly
    )
```

**Step 5: Commit**
```bash
git add src/sp500_rl/features.py
git commit -m "feat: daily feature store with weekly Alpha158 caching"
```

---

### Task 4: Rename `MonthlySimulator` → `Simulator` (generalized)

**Files:**
- Modify: `src/sp500_rl/simulator.py`
- Modify: `src/sp500_rl/main.py`
- Modify: `src/sp500_rl/baselines.py`
- Modify: `src/sp500_rl/evaluation.py`

**Step 1: Rename class**

In `simulator.py`:
```python
class Simulator:  # was MonthlySimulator
```

**Step 2: Update all imports**

In `main.py`, `baselines.py`, `evaluation.py`:
```python
from .simulator import Simulator  # was MonthlySimulator
```

And all usages: `MonthlySimulator(` → `Simulator(`

**Step 3: Commit**
```bash
git add src/sp500_rl/simulator.py src/sp500_rl/main.py src/sp500_rl/baselines.py src/sp500_rl/evaluation.py
git commit -m "refactor: rename MonthlySimulator to Simulator"
```

---

### Task 5: Update evaluation annualization

**Files:**
- Modify: `src/sp500_rl/evaluation.py`

**Step 1: Find all hardcoded `* 12` or `sqrt(12)` annualization**

Replace with config-driven annualization:

```python
# Before (hardcoded monthly):
ann_vol = vol * np.sqrt(12)
cagr = (1 + total_return) ** (12 / n_periods) - 1

# After (frequency-aware):
ann_factor = config.annualization_factor  # 252 for daily, 12 for monthly
ann_vol = vol * np.sqrt(ann_factor)
cagr = (1 + total_return) ** (ann_factor / n_periods) - 1
```

Pass `config` (or just `annualization_factor`) to all evaluation functions that compute annualized metrics.

**Step 2: Commit**
```bash
git add src/sp500_rl/evaluation.py
git commit -m "feat: frequency-aware annualization in evaluation metrics"
```

---

### Task 6: Update LightGBM alpha targets for daily

**Files:**
- Modify: `src/sp500_rl/alpha/lgbm_alpha.py`

**Step 1: Change forward return target from 1-month to 5-day**

When `config.rebalance_freq == "daily"`, the LightGBM target should be 5-day forward return (cross-sectional pct-ranked) instead of 1-month. This gives a weekly-horizon prediction that stays relevant across the Mon-Fri cache window.

```python
if config.rebalance_freq == "daily":
    forward_days = 5  # 1-week horizon
else:
    forward_days = 21  # ~1 month horizon
```

**Step 2: Commit**
```bash
git add src/sp500_rl/alpha/lgbm_alpha.py
git commit -m "feat: 5-day forward return target for daily frequency LightGBM"
```

---

### Task 7: Update `main.py` to wire daily schedule

**Files:**
- Modify: `src/sp500_rl/main.py`

**Step 1: Pass `config` to `build_feature_store` so it knows the frequency**

The feature store builder needs to know `config.rebalance_freq` to choose daily vs monthly schedule. Ensure config is passed through.

**Step 2: Update snapshot slicing for train/val/test**

Currently slices snapshots by month labels. For daily, slice by date ranges:

```python
train_snaps = [s for s in store.snapshots if config.train_start <= str(s.execution_date.date()) <= config.train_end]
val_snaps = [s for s in store.snapshots if config.val_start <= str(s.execution_date.date()) <= config.val_end]
test_snaps = [s for s in store.snapshots if config.test_start <= str(s.execution_date.date()) <= config.test_end]
```

**Step 3: Commit**
```bash
git add src/sp500_rl/main.py
git commit -m "feat: wire daily schedule in main training pipeline"
```

---

### Task 8: Create `alpha_v11_daily.json` config

**Files:**
- Create: `configs/alpha_v11_daily.json`

```json
{
  "run_id": "alpha_v11_daily",
  "rebalance_freq": "daily",
  "feature_refresh_freq": "weekly",
  "cost_bps": 5,
  "cost_rate": 0.0005,
  "lambda_tc": 0.02,
  "lambda_te": 0.05,
  "lambda_dd": 0.05,
  "lambda_invest": 0.005,
  "alpha_enabled": true,
  "alpha_model_type": "lgbm",
  "alpha_policy_enabled": true,
  "dense_reward_enabled": true,
  "dense_reward_weight": 0.3,
  "use_macro_features": true,
  "use_regime_embedding": true,
  "total_updates": 15000,
  "early_stop_patience_evals": 60,
  "entropy_coef_start": 0.02,
  "entropy_coef_final": 0.005,
  "n_eligible": 200,
  "k_select": 25,
  "notes": "alpha_v11_daily: Daily rebalance + weekly Alpha158 cache. 252 reward signals/yr. 5bps costs. LightGBM 5-day forward return targets. AlphaPortfolioPolicy. Dense weekly rewards."
}
```

(Fill remaining fields from v10 config as base)

**Step 4: Commit**
```bash
git add configs/alpha_v11_daily.json
git commit -m "feat: add alpha_v11_daily config for daily frequency training"
```

---

### Task 9: Smoke test — validate daily pipeline end-to-end

**Step 1: Validate config loads**
```bash
.venv/Scripts/python -c "
from sp500_rl.config import RunConfig
import json
with open('configs/alpha_v11_daily.json') as f:
    cfg = RunConfig(**json.load(f))
print(f'OK: {cfg.run_id}, freq={cfg.rebalance_freq}, ann={cfg.annualization_factor}')
"
```

**Step 2: Test daily schedule generation**
```bash
.venv/Scripts/python -c "
from sp500_rl.calendar import build_daily_schedule
import pandas as pd
dates = pd.bdate_range('2024-01-01', '2024-01-31')
sched = build_daily_schedule(pd.Series(dates))
print(f'{len(sched)} daily decisions')
for s in sched[:5]:
    print(f'  {s.label}: refresh={s.feature_refresh}')
"
```

**Step 3: Test feature store builds with daily schedule**
```bash
.venv/Scripts/python -c "
# Quick test: build feature store for 1 month of daily data
from sp500_rl.config import RunConfig
import json
with open('configs/alpha_v11_daily.json') as f:
    cfg = RunConfig(**json.load(f))
# If this doesn't crash, the wiring works
print('Feature store wiring OK')
"
```

**Step 4: Commit any fixes**

---

### Task 10: Launch training with sp500-training skill

Follow the `sp500-training` skill checklist:
1. Kill GPU hogs
2. Verify VRAM (need 9GB+)
3. Validate config
4. Launch: `.venv/Scripts/python -m sp500_rl.main run --config configs/alpha_v11_daily.json`
5. Verify live_progress.json shows `state: running`

---

## Implementation Notes

- **Backward compatibility**: Monthly configs still work — `rebalance_freq` defaults to `"monthly"`, which triggers `build_monthly_schedule()` as before.
- **Feature store size**: Daily schedule for 2011-2024 = ~3,400 snapshots (vs 156 monthly). But with weekly caching, only ~700 need full feature computation. Memory should be fine.
- **PPO rollout**: No changes needed — PPO already iterates over snapshots. More snapshots = more data per rollout, which is the whole point.
- **Baselines**: Baselines (momentum, equal-weight, SPY) will also run daily if the feature store is daily. Their comparison becomes apples-to-apples.
