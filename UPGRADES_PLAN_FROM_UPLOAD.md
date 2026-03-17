# Upgrades Implementation Plan (from `upgrades_before_build.md`)

## Goal
Apply the uploaded upgrades in a controlled sequence that improves robustness first, then model quality, while minimizing refactor risk.

## Chosen Path
Default path for this project: **Path B ("Best Value")**

- Implement U1, U2, U3, U4 first.
- Implement U5 next.
- Keep U6 as a scheduled follow-on after U5 is stable.
- Defer U7+ until U1-U6 are fully green.

## Current Baseline Status

- U1 checkpointing by best validation: **partial**
  - In-memory best state exists in trainer, but no `checkpoints/checkpoint_best.pt` artifact and no `validation_history.csv`.
- U2 leakage sentinel audit: **missing**
  - No per-feature per-month max-date audit artifact yet.
- U3 cost/slippage/delist config: **partial**
  - `cost_rate` and `delist_penalty_rate` exist.
  - `slippage_bps` config and execution handling are missing.
- U4 deterministic runner: **present**
  - Reproducible run entrypoint exists (`python -m sp500_rl.main run --config ...`) with seed setup.
- U5 attention pooling: **missing**
  - Current model uses masked mean pooling.
- U6 separate actor/critic trunks: **missing**
  - Current model uses shared encoder then heads.

## Phase 1 - Robustness Upgrades (U1-U4)

### 1.1 U1 Checkpoint + Validation History
Files:
- `src/sp500_rl/training/ppo.py`
- `src/sp500_rl/main.py`
- `src/sp500_rl/artifacts.py`

Tasks:
- Add run-scoped checkpoint directory at `runs/<run_id>/checkpoints/`.
- Save `checkpoint_best.pt` whenever validation IR improves.
- Save `checkpoint_last.pt` at end of training loop.
- Write `validation_history.csv` with columns:
  - `update,val_ir,val_active_cagr,val_maxdd,is_best`
- Ensure test evaluation explicitly loads `checkpoint_best.pt`.

Acceptance:
- Running one training job produces both checkpoint files and validation history.
- Summary metrics indicate checkpoint source used for test.

### 1.2 U2 Leakage Sentinel Audit
Files:
- `src/sp500_rl/features.py`
- `src/sp500_rl/guardrails.py`
- `src/sp500_rl/artifacts.py`

Tasks:
- Track max source date used for each feature block per decision month:
  - `ret_1m,ret_3m,ret_6m,ret_12m,vol_3m,vol_6m,ma_ratio_3_12,volume_z_3m,spy_ret_1m,spy_ret_3m,spy_vol_3m,breadth_3m`
- Write `leakage_audit.csv` with:
  - `decision_date,feature_name,max_date_used,passes_guard`
- Add hard assertion `max_date_used <= decision_date` with failure logging.
- Surface leakage pass/fail on guardrails page.

Acceptance:
- Every run writes `leakage_audit.csv`.
- Guardrails fail if any row violates the sentinel rule.

### 1.3 U3 Config Parameterization
Files:
- `src/sp500_rl/config.py`
- `src/sp500_rl/simulator.py`
- `configs/default.json`
- `dashboard/app.py`

Tasks:
- Add config fields:
  - `cost_bps` (default 10)
  - `slippage_bps` (default 0)
  - `delist_penalty_bps` (default 200)
- Keep backward compatibility by deriving rates:
  - `cost_rate = cost_bps / 10000`
  - `slippage_rate = slippage_bps / 10000`
  - `delist_penalty_rate = delist_penalty_bps / 10000`
- Apply slippage in execution return path when non-zero.
- Ensure all three values are written to `config.json` and visible in runs index/dashboard filters.

Acceptance:
- Sensitivity runs can vary cost/slippage/delist from config only.
- No code edits required to change friction assumptions.

### 1.4 U4 Runner Hardening
Files:
- `src/sp500_rl/main.py`
- `src/sp500_rl/utils/seeding.py`

Tasks:
- Add `run_experiment` alias CLI command matching uploaded spec style.
- Ensure deterministic run stamp includes:
  - seed, fold, data_version_id, git hash, device
- Add preflight check output showing exact resolved config before execution.

Acceptance:
- `python -m sp500_rl.main run_experiment --config ... --fold ... --seed ...` works.
- Re-running with same inputs reproduces identical outputs on same hardware/software.

## Phase 2 - Model Upgrade (U5 Attention Pooling)

Files:
- `src/sp500_rl/model.py`
- `src/sp500_rl/training/ppo.py`
- `tests/unit/test_model_pooling.py` (new)

Tasks:
- Replace masked mean pooling with masked multi-head attention pooling (4 heads).
- Use learned query vector `q`, keys/values from per-asset embeddings.
- Maintain strict mask behavior (padded assets must have zero attention).
- Keep all downstream action, projection, reward, and evaluation logic unchanged.
- Add config switch:
  - `pooling_type: "mean" | "attention"` default `"attention"` for upgraded profile.

Acceptance:
- Unit tests verify padded assets have no influence.
- Training runs complete with no shape or NaN issues.
- Baseline regression test confirms only pooling path changed behavior.

## Phase 3 - Stabilization Upgrade (U6 Separate Trunks)

Files:
- `src/sp500_rl/model.py`
- `tests/unit/test_model_shapes.py` (new)

Tasks:
- Introduce shared stem `13 -> 128`.
- Add actor trunk `128 -> 128` and critic trunk `128 -> 128`.
- Use actor trunk for score path and critic trunk for value path.
- Keep loss and PPO interface unchanged.

Acceptance:
- Existing PPO training loop works unchanged.
- Model shape tests and inference smoke tests pass.

## Deferred Queue (Not in This Upgrade Sprint)

- U7 position-state features.
- U8 auxiliary supervised head.
- U9 regime embedding.
- U10 VWAP-style execution realism.
- U11/U12/U13 major architecture expansions.

## Execution Order

1. U1 checkpointing + validation history.
2. U2 leakage sentinel logging.
3. U3 config parameterization (cost/slippage/delist bps).
4. U4 runner hardening.
5. U5 attention pooling.
6. U6 split actor/critic trunks.
7. Re-run smoke and regression tests.
8. Run one full fold x 5 seeds.
9. Update dashboard and docs for new artifacts.

## Validation Gates

- Gate A: all existing tests pass after each upgrade step.
- Gate B: new tests for checkpointing and leakage audit pass.
- Gate C: one smoke run writes all required artifacts.
- Gate D: one full fold run completes with no guardrail violations.
- Gate E: dashboard loads upgraded run artifacts without schema errors.

## New Artifacts to Add

- `runs/<run_id>/checkpoints/checkpoint_best.pt`
- `runs/<run_id>/checkpoints/checkpoint_last.pt`
- `runs/<run_id>/validation_history.csv`
- `runs/<run_id>/leakage_audit.csv`

## Definition of Done

- U1-U6 implemented.
- Guardrails include leakage sentinel result.
- Config supports bps friction controls and slippage.
- Attention pooling is default upgraded architecture.
- Full run + dashboard validated with upgraded artifacts.
