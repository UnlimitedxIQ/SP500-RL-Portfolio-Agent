# SP500 RL Portfolio Agent — Codebase Context Map

## Architecture Overview

PPO-based reinforcement learning agent that selects 50 stocks from ~450 S&P 500 eligible names each rebalance period (monthly or daily). Three-layer architecture: (1) Feature Engine builds cross-sectional features from price/fundamental data, (2) optional supervised alpha model (LightGBM ensemble) predicts forward returns, (3) PPO policy learns portfolio construction given features or alpha scores. Data flows: raw parquets → DataBundle → FeatureStore → Simulator+PPO → evaluation metrics.

## Module Map

### `src/sp500_rl/constants.py`
- **Purpose**: Immutable PRD constants (universe size, PPO hyperparams, reward params, feature dims)
- **Key classes**: `PRDConstants` (frozen dataclass)
- **Key values**: `N_ELIGIBLE=450`, `K_SELECT=50`, `FEATURE_DIM=25`, `GAMMA=0.99`, `SEQUENCE_FEAT_DIM=5`
- **Exports**: `PRD` (singleton), `REQUIRED_TABLES`, `GICS_11`

### `src/sp500_rl/config.py`
- **Purpose**: Pydantic-validated run configuration (~80 fields)
- **Key classes**: `RunConfig`, `FoldSpec`, `DateRange`
- **Key functions**: `apply_fold()`, `detect_git_commit_hash()`, `ranges_from_config()`
- **Config groups**: data source, universe constraints, costs, reward lambdas, PPO hyperparams, model arch, alpha settings, rebalance freq
- **Validation**: cross-field validators for bps/rate sync, fold dates, architectural bounds

### `src/sp500_rl/data/schemas.py`
- **Purpose**: DataBundle definition + validation functions for each table
- **Key classes**: `DataBundle` (membership, prices, sectors, benchmark, fundamentals, macro, fundamentals_quarterly, ibes_estimates)
- **Key functions**: `validate_prices()`, `validate_membership()`, `validate_sectors()`, `validate_benchmark()`, `validate_macro()`, `validate_fundamentals_quarterly()`

### `src/sp500_rl/data/wrds_pull.py`
- **Purpose**: Pull canonical data from WRDS (CRSP prices + shares_out, S&P 500 membership, GICS sectors, SPY benchmark, Compustat fundamentals, IBES estimates)
- **Key functions**: `pull_wrds_canonical(out_dir, start_date)` → saves parquets + manifest
- **Auth**: `WRDS_USERNAME`, `WRDS_PASSWORD` env vars; `WRDS_ALLOW_INTERACTIVE=1` for first-time caching
- **Output files**: `membership_intervals.parquet`, `prices_daily.parquet` (includes `shares_out`), `sectors.parquet`, `benchmark_daily.parquet`, `permno_ticker.parquet`, `fundamentals_quarterly.parquet`, `ibes_estimates.parquet`, `data_manifest.json`

### `src/sp500_rl/data/loaders.py`
- **Purpose**: Load canonical parquets into `DataBundle`
- **Key functions**: `load_canonical_data(data_dir, require_manifest)`

### `src/sp500_rl/data/kaggle_pull.py`
- **Purpose**: Pull and transform Kaggle SP500 dataset to canonical format
- **Key functions**: `pull_kaggle_canonical(out_dir, dataset, raw_dir)`

### `src/sp500_rl/data/yfinance_pull.py`
- **Purpose**: Pull quarterly fundamentals from yfinance for dynamic features
- **Key functions**: `pull_yfinance_quarterly()`

### `src/sp500_rl/calendar.py`
- **Purpose**: Build rebalance schedules (monthly or daily)
- **Key classes**: `RebalanceDecision` (decision_date, execution_date, next_execution_date, feature_refresh flag)
- **Key functions**: `build_monthly_schedule()`, `build_daily_schedule()` (with weekly feature refresh)

### `src/sp500_rl/features.py`
- **Purpose**: Build cross-sectional feature snapshots from price/fundamental data
- **Key classes**: `FeatureSnapshot` (x, context, mask, permnos, sectors, aux_targets, seq_x), `FeatureStore` (list of snapshots + schedule + leakage_audit)
- **Key functions**: `build_feature_store(data, n_eligible, ...)` — main entry point
- **Feature columns**: 25 features (8 momentum + 5 price/vol + 4 alpha/earnings + 3 static fund + 4 dynamic fund + 1 sentiment)
- **Internal**: `_feature_row()` per-stock, `_pad_snapshot()` to fixed N_ELIGIBLE, `_pct_rank()` cross-sectional
- **Leakage audit**: checks `max_date_used <= decision_date` for every feature

### `src/sp500_rl/alpha158.py`
- **Purpose**: Alpha158-style factor library (63 factors: momentum, mean-reversion, vol, volume, patterns)
- **Key functions**: `compute_alpha158(prices_df, ...)` — computes cross-sectional factors per date

### `src/sp500_rl/alpha/lgbm_alpha.py`
- **Purpose**: LightGBM walk-forward alpha model (5-seed ensemble, expanding window)
- **Key classes**: `LGBMAlphaConfig`, `AlphaSnapshot`, `WalkForwardResult`
- **Key functions**: `walk_forward(feature_dfs, target_series, config)` — trains LightGBM on expanding window
- **Helpers**: `_pct_rank_array()`, `_rank_ic()`

### `src/sp500_rl/alpha/ensemble.py`
- **Purpose**: IC-weighted ensemble combination of alpha models + universe alignment
- **Key classes**: `EnsembleConfig`, `EnsembleResult`, `AlphaEnsemble`
- **Key functions**: `AlphaEnsemble.combine(model_snapshots, forward_returns)`, `update_ic()`, `_compute_weights()`, `align_to_universe(alpha_snapshots, padded_permnos_by_date, n_eligible)` → `(scores[T,N,alpha_dim], dates, permnos)`

### `src/sp500_rl/model.py`
- **Purpose**: Neural network architectures for portfolio construction
- **Key classes**:
  - `PortfolioActorCritic` (~2M params) — full model with stem, SET transformer, GNN, attention pool, aux heads
  - `AlphaPortfolioPolicy` (~100K params) — simplified model consuming pre-computed alpha scores
  - `SequenceEncoder` (LSTM/TCN/Transformer)
  - `SectorGNNLayer` — message-passing on GICS sectors
- **Forward signature**: `(x, w_state, context, mask, seq_x, sector_ids)` → `(scores, value, aux_pred, aux_pred_3m, aux_pred_vol)`

### `src/sp500_rl/simulator.py`
- **Purpose**: Portfolio simulation (step through snapshots, compute returns, costs, delisting)
- **Key classes**: `Simulator`, `EpisodeState`, `SimStepOutput`
- **Key functions**: `Simulator.step(snapshot, raw_weights, state)`, `Simulator.benchmark_return()`

### `src/sp500_rl/projection.py`
- **Purpose**: Constrained weight projection (name cap, sector cap, budget=1, long-only)
- **Key functions**: `project_weights(raw_weights, mask, sectors, config)` → `ProjectionResult`

### `src/sp500_rl/reward.py`
- **Purpose**: Reward computation + dense reward functions
- **Key classes**: `RewardState`, `RewardComponents`, `DifferentialSharpeState`
- **Key functions**: `compute_reward()` — active return - TC - TE - DD penalties
- **Dead code**: `compute_weekly_dense_rewards()`, `differential_sharpe_reward()` — fully implemented but NEVER called from ppo.py

### `src/sp500_rl/training/ppo.py`
- **Purpose**: PPO training loop with rollout collection, GAE, minibatch updates
- **Key classes**: `TrainResult`, `StaticTensorCache`, `RunningMeanStd`
- **Key functions**: `train_ppo(config, simulator, train_snaps, val_snaps, ...)` — main training entry
- **Signature accepts**: `train_alpha_scores`, `val_alpha_scores` — but `main.py` NEVER passes them
- **GAE**: uses `config.gamma` (line 921) — not hardcoded
- **Alpha path**: creates `AlphaPortfolioPolicy` if `alpha_policy_enabled and train_alpha_scores is not None`

### `src/sp500_rl/training/actions.py`
- **Purpose**: Action sampling (Plackett-Luce top-k), entropy, log-prob computation
- **Key functions**: `sample_topk_plackett()`, `deterministic_topk()`, `entropy_of_scores()`, `log_prob_of_selected()`

### `src/sp500_rl/evaluation.py`
- **Purpose**: Full evaluation suite (PPO policy + baselines + cost sensitivity)
- **Key classes**: `EvaluationOutput`
- **Key functions**: `evaluate_suite()`, `run_model_policy()`, `compute_metrics()`, `snapshots_in_range()`, `bootstrap_active_ci()`, `regime_metrics()`

### `src/sp500_rl/fundamentals.py`
- **Purpose**: Compute fundamental + analyst features from Compustat and IBES data
- **Key functions**: `compute_compustat_features(fundamentals, prices, as_of_date)` → pb_ratio, pe_ratio, earnings_yield, roe, debt_equity, asset_growth; `compute_ibes_features(ibes, as_of_date)` → revision_1m, revision_3m, analyst_dispersion, coverage_change
- **Processing**: winsorize at 1st/99th pct → cross-sectional z-score

### `src/sp500_rl/main.py`
- **Purpose**: CLI entry point + pipeline orchestration
- **Key functions**: `run_pipeline(config_path)`, `build_alpha_inputs(feature_store, config, snapshots)`
- **Alpha wiring**: if `config.alpha_enabled`, calls `build_alpha_inputs()` → LightGBM walk-forward → `align_to_universe()` → passes scores to `train_ppo()`
- **Feature store caching**: disk cache at `data/cache/fs_{hash}` keyed by 6 config fields

### `src/sp500_rl/baselines.py`
- **Purpose**: Baseline strategies (equal weight, momentum top-k, low-vol, mom+vol filter, benchmark-only)

### `src/sp500_rl/guardrails.py`
- **Purpose**: Post-training guardrail checks (diversification, turnover, drawdown)

### `src/sp500_rl/artifacts.py`
- **Purpose**: Write run output package (config, metrics, parquets)

## Config Fields Quick Reference

| Field | Type | Default | Effect |
|-------|------|---------|--------|
| `data_source` | str | "kaggle" | kaggle \| canonical \| wrds |
| `rebalance_freq` | str | "monthly" | daily \| weekly \| monthly |
| `n_eligible` | int | 450 | Universe size per snapshot |
| `k_select` | int | 50 | Stocks selected per rebalance |
| `gamma` | float | 0.99 | GAE discount factor |
| `alpha_enabled` | bool | False | Enable supervised alpha pipeline |
| `alpha_policy_enabled` | bool | False | Use AlphaPortfolioPolicy |
| `dense_reward_enabled` | bool | False | Weekly intermediate rewards |
| `dense_reward_weight` | float | 0.3 | Blend weight for dense vs sparse |
| `aux_loss_alpha` | float | 0.10 | 1m aux head loss weight |
| `aux_loss_alpha_3m` | float | 0.05 | 3m aux head loss weight |
| `aux_loss_alpha_vol` | float | 0.05 | Vol aux head loss weight |

## Data Flow

```
Raw Data (Kaggle/WRDS/Canonical parquets)
    ↓ load_canonical_data()
DataBundle (membership, prices, sectors, benchmark, fundamentals, macro)
    ↓ build_feature_store()
FeatureStore (list[FeatureSnapshot], schedule, leakage_audit)
    ↓                              ↓
Simulator                    [optional] Alpha Pipeline
    ↓                         LGBMAlphaModel.walk_forward()
    ↓                         AlphaEnsemble.combine()
    ↓                              ↓
train_ppo(config, simulator, snaps, alpha_scores?)
    ↓ rollout loop → GAE → minibatch PPO updates
TrainResult (model, best_state_dict, history)
    ↓ evaluate_suite()
EvaluationOutput (strategy_results, summary_metrics)
    ↓ write_run_package()
runs/{run_id}/ (artifacts, checkpoints, metrics)
```

## Known Issues / Dead Code

| Item | Location | Status |
|------|----------|--------|
| `compute_weekly_dense_rewards()` | `reward.py:119` | Still unused (daily dense reward uses `differential_sharpe_reward()` instead) |
| `differential_sharpe_reward()` | `reward.py:93` | FIXED — wired into ppo.py rollout loop when `config.dense_reward_enabled` |
| `train_alpha_scores` param | `ppo.py:489` | FIXED — main.py now passes alpha scores via `build_alpha_inputs()` |
| `AlphaPortfolioPolicy` | `model.py:374` | FIXED — activates when `alpha_enabled=true` and alpha scores are built |
| Alpha pipeline orchestration | `main.py` | FIXED — `build_alpha_inputs()` added, wires LightGBM → ensemble → train_ppo |
| `align_to_universe()` | `ensemble.py` | FIXED — maps variable-length scores to fixed N_ELIGIBLE-slot padded layout |
| Feature store caching | `main.py` | FIXED — disk cache with md5 hash of 6 config fields |
| WRDS Compustat/IBES | `wrds_pull.py` | FIXED — queries added for `fundamentals_quarterly.parquet` + `ibes_estimates.parquet` |
| gamma=1.0 GAE instability | `configs/alpha_v11_daily.json` | FIXED — changed to gamma=0.99 |
| Circular aux heads | `configs/alpha_v11_daily.json` | FIXED — aux_loss weights set to 0.0 when alpha_policy_enabled |
