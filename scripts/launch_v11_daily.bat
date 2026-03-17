@echo off
REM Kill GPU hogs before training
taskkill /F /IM "Overwatch.exe" 2>nul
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

REM Wait a moment for GPU memory to free
timeout /t 5 /nobreak >nul

REM Launch training
cd /d "C:\Users\bryso\sp500-rl-portfolio-agent-dashboard-v1"
.venv\Scripts\python -m sp500_rl.main run --config configs/alpha_v11_daily.json

REM Self-delete the scheduled task after run completes
schtasks /Delete /TN "SP500_v11_daily_training" /F 2>nul
