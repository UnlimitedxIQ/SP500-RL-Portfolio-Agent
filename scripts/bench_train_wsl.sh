#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: scripts/bench_train_wsl.sh <config> [run_id]"
  exit 1
fi

CONFIG="$1"
RUN_ID="${2:-$(date +%Y%m%d_%H%M%S)}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-.venv_wsl/bin/python}"
START_TS="$(date +%s)"
PYTHONPATH=src "$PYTHON_BIN" -m run_experiment --config "$CONFIG" --run-id "$RUN_ID"
END_TS="$(date +%s)"
ELAPSED="$((END_TS - START_TS))"

echo "elapsed_sec=${ELAPSED} run_id=${RUN_ID}"
