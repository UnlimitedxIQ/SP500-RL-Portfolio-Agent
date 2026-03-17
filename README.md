# S&P 500 RL Portfolio Agent + Dashboard (V1)

This project implements the PRD in `final_prd_codex_ready.md` as the source of truth.

## Quick Start

```powershell
cd C:\Users\bryso\sp500-rl-portfolio-agent-dashboard-v1
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
pytest
```

## Build Order (PRD-Locked)

1. Data loaders + feature pipeline
2. Simulator + projection + logs
3. Baselines + evaluation harness
4. PPO model + training + early stopping
5. Artifact writing
6. Dashboard

## Main Commands

```powershell
# Pull canonical datasets from Kaggle (default data source)
# Requires Kaggle credentials via %USERPROFILE%\.kaggle\kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY.
python scripts/pull_kaggle_data.py --out-dir data --dataset andrewmvd/sp-500-stocks

# Run a fold/seed training job
# If canonical tables are missing, this auto-prepares data from Kaggle by default.
python -m sp500_rl.main run --config configs/default.json

# Deterministic one-command runner (supports fold/seed overrides)
python -m run_experiment --config configs/default.json --fold 1 --seed 0

# Optional: pull WRDS canonical datasets (requires WRDS credentials)
python scripts/pull_wrds_data.py --out-dir data

# Build runs index for dashboard
python -m sp500_rl.main build-index --runs-dir runs --out runs_index.parquet

# Launch dashboard
streamlit run dashboard/app.py
```
