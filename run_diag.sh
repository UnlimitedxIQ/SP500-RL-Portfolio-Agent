#!/bin/bash
cd /mnt/c/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1
export VIRTUAL_ENV="$PWD/.venv_wsl"
export PATH="$VIRTUAL_ENV/bin:$PATH"
python3 diagnose_passivity.py 2>&1
