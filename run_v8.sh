#!/bin/bash
cd /mnt/c/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1
export PYTHONPATH=/mnt/c/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1/src
.venv_wsl/bin/python -m sp500_rl.main run --config configs/alpha_v8_learner.json 2>&1 | tee runs/alpha_v8_learner_log.txt
