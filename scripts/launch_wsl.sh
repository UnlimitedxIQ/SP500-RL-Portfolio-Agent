#!/bin/bash
# scripts/launch_wsl.sh - Launch training under WSL for torch.compile support
set -euo pipefail

CONFIG="${1:?Usage: launch_wsl.sh <config.json>}"
PROJ="/mnt/c/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1"
VENV="$PROJ/.venv_wsl"

cd "$PROJ"
source "$VENV/bin/activate"
python run_experiment.py --config "$CONFIG"
