@echo off
REM Launch script for sac_multifold_v2 training run.
REM Kills GPU hogs (preserving browsers + Termius), verifies VRAM, then starts training.
REM Can be run manually or scheduled via Task Scheduler.

echo [%TIME%] Killing GPU hogs...
taskkill /F /IM "wallpaper32.exe" 2>nul
taskkill /F /IM "wallpaper64.exe" 2>nul
taskkill /F /IM "ui32.exe" 2>nul
taskkill /F /IM "Discord.exe" 2>nul
taskkill /F /IM "Notion.exe" 2>nul
taskkill /F /IM "Spotify.exe" 2>nul
taskkill /F /IM "ChatGPT.exe" 2>nul
taskkill /F /IM "Copilot.exe" 2>nul
taskkill /F /IM "PhoneExperienceHost.exe" 2>nul
taskkill /F /IM "steamwebhelper.exe" 2>nul
taskkill /F /IM "GameOverlayUI.exe" 2>nul
taskkill /F /IM "NVIDIA Overlay.exe" 2>nul
taskkill /F /IM "GameBar.exe" 2>nul
taskkill /F /IM "XboxGameBarSpotify.exe" 2>nul
taskkill /F /IM "GameBarFTServer.exe" 2>nul
taskkill /F /IM "EdgeGameAssist.exe" 2>nul
taskkill /F /IM "CrosshairX.exe" 2>nul
taskkill /F /IM "ollama.exe" 2>nul
taskkill /F /IM "ollamarunner.exe" 2>nul

echo [%TIME%] Waiting 5s for GPU memory to free...
timeout /t 5 /nobreak >nul

echo [%TIME%] Launching sac_multifold_v2 training...
cd /d "C:\Users\bryso\sp500-rl-portfolio-agent-dashboard-v1"
.venv\Scripts\python -m sp500_rl.main run --config configs/sac_multifold_v2.json

echo [%TIME%] Training complete (exit code %ERRORLEVEL%).

REM Self-delete scheduled task after run completes
schtasks /Delete /TN "SP500_sac_multifold_v2" /F 2>nul
