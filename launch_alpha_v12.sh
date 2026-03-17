#!/bin/bash
cd "C:/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1"

# Kill GPU hogs (Windows tasklist-style)
taskkill /IM ollama.exe /F 2>/dev/null || echo "Ollama not running"
taskkill /IM overwatch.exe /F 2>/dev/null || echo "Overwatch not running"

# Launch training
echo "Starting alpha_v12_wrds_daily training..."
.venv/Scripts/python -m sp500_rl.main run --config configs/alpha_v12_wrds_daily.json

echo "Training completed or errored"
