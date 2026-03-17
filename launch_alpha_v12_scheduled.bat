@echo off
cd /d C:\Users\bryso\sp500-rl-portfolio-agent-dashboard-v1
set PYTHONUNBUFFERED=1
.venv\Scripts\python.exe -u -m sp500_rl.main run --config configs\alpha_v12_wrds_daily.json >> runs\alpha_v12_wrds_daily\training_log.txt 2>&1
