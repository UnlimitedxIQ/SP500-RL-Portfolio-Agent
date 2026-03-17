#!/bin/bash
set -e
cd /mnt/c/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1
export VIRTUAL_ENV=/mnt/c/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1/.venv_wsl
export PATH="$VIRTUAL_ENV/bin:$PATH"
mkdir -p runs
echo "=== alpha_v7_quality starting at $(date) ==="
python3 run_experiment.py --config configs/alpha_v7_quality.json 2>&1 | tee runs/alpha_v7_quality.log
echo "=== Finished with exit code $? at $(date) ==="
