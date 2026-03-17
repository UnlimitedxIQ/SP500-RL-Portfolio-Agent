"""Launcher script for SAC WRDS 20yr training run.

Kills GPU hogs (preserving browsers + Termius), verifies VRAM, then starts training.
Designed to be called by Windows Task Scheduler at 2 AM.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GPU_HOGS = [
    "wallpaper32", "wallpaper64", "ui32",
    "Discord", "Notion", "Spotify", "ChatGPT", "Copilot",
    "PhoneExperienceHost",
    "steamwebhelper", "GameOverlayUI",
    "NVIDIA Overlay", "GameBar", "XboxGameBarSpotify",
    "GameBarFTServer", "EdgeGameAssist",
    "CrosshairX", "ollama", "ollamarunner",
]

KEEP_ALIVE = {"chrome", "msedge", "msedgewebview2", "Termius"}

MIN_VRAM_GB = 9.0


def kill_gpu_hogs() -> None:
    print("── Killing GPU hogs ──────────────────────────────────────")
    for proc_name in GPU_HOGS:
        if proc_name.lower() in {k.lower() for k in KEEP_ALIVE}:
            continue
        subprocess.run(
            ["taskkill", "/F", "/IM", f"{proc_name}.exe"],
            capture_output=True,
        )
    time.sleep(3)
    print("Done.")


def check_vram() -> float:
    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available!")
        sys.exit(1)

    free, total = torch.cuda.mem_get_info()
    free_gb = free / 1e9
    total_gb = total / 1e9
    print(f"VRAM: {free_gb:.1f}GB free / {total_gb:.1f}GB total")

    if free_gb < MIN_VRAM_GB:
        print(f"ERROR: Need {MIN_VRAM_GB}GB free VRAM, only {free_gb:.1f}GB available!")
        sys.exit(1)

    return free_gb


def launch_training() -> None:
    config_path = PROJECT_ROOT / "configs" / "sac_4hr_run.json"
    print(f"── Launching SAC training ────────────────────────────────")
    print(f"Config: {config_path}")

    result = subprocess.run(
        [
            sys.executable, "-m", "sp500_rl.main",
            "run", "--config", str(config_path),
        ],
        cwd=str(PROJECT_ROOT),
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    kill_gpu_hogs()
    check_vram()
    launch_training()
