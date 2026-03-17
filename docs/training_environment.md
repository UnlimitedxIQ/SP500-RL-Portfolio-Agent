# Training Environment

## Windows baseline

```powershell
cd C:\Users\bryso\sp500-rl-portfolio-agent-dashboard-v1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\bench_train.ps1 -Config configs\probe_quality_env16.json -RunId probe_local
```

Artifacts:
- `runs/<run_id>/live_progress.json`
- `runs/<run_id>/summary_metrics.json`
- `runs/<run_id>/bench_metrics.json`

## WSL2 / Linux setup

```bash
cd /mnt/c/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1
bash scripts/setup_wsl_training.sh
```

## WSL2 / Linux benchmark

```bash
cd /mnt/c/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1
bash scripts/bench_train_wsl.sh configs/probe_quality_env16.json probe_wsl
```

The WSL path uses `.venv_wsl` so it does not conflict with the Windows `.venv`.

## What to compare

- `wall_time_sec`
- `samples_per_sec`
- `rollout_time_sec`
- `optimizer_time_sec`
- `validation_time_sec`
- `peak_gpu_mem_mb`
- `compile_enabled`
- `amp_enabled`
- `optimizer_fused`

## Fast validation defaults

The trainer now supports:
- `validation_mode = "fast"`
- `validation_stride = 2`
- `full_validation_every_updates = 10`

Shorter probe and POC runs should use those defaults unless a full-fidelity validation pass is explicitly required for final reporting.
