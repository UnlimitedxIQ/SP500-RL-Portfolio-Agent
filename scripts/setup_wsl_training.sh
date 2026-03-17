#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${1:-/mnt/c/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1}"
cd "$REPO_ROOT"

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip build-essential

python3 -m venv .venv_wsl
source .venv_wsl/bin/activate
python -m pip install --upgrade pip wheel setuptools
python -m pip install -r requirements.txt

python - <<'PY'
import json
import sys

try:
    import torch
    payload = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    try:
        import triton  # noqa: F401
        payload["triton"] = "installed"
    except Exception:
        payload["triton"] = "missing"
    print(json.dumps(payload, indent=2))
except Exception as exc:
    print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
    raise
PY
