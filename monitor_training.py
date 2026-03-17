#!/usr/bin/env python3
"""Monitor alpha_v12_wrds_daily training progress."""
import json
import os
import subprocess
import time
from pathlib import Path

RUN_DIR = Path("runs/alpha_v12_wrds_daily")
LOG_FILE = RUN_DIR / "training.log"
PROGRESS_FILE = RUN_DIR / "live_progress.json"
CHECKPOINT_DIR = RUN_DIR / "checkpoints"

def get_log_size_mb():
    if LOG_FILE.exists():
        return LOG_FILE.stat().st_size / (1024 * 1024)
    return 0

def count_log_lines():
    if LOG_FILE.exists():
        result = subprocess.run(["wc", "-l", str(LOG_FILE)], capture_output=True, text=True)
        return int(result.stdout.split()[0])
    return 0

def get_latest_checkpoint():
    if CHECKPOINT_DIR.exists():
        checkpoints = sorted(CHECKPOINT_DIR.glob("checkpoint_*.pkl"))
        if checkpoints:
            return checkpoints[-1].name
    return None

def get_progress():
    if PROGRESS_FILE.exists():
        try:
            with open(PROGRESS_FILE) as f:
                return json.load(f)
        except:
            return None
    return None

def main():
    print("\n" + "="*60)
    print("Training Monitor: alpha_v12_wrds_daily")
    print("="*60)

    while True:
        log_mb = get_log_size_mb()
        log_lines = count_log_lines()
        latest_ckpt = get_latest_checkpoint()
        progress = get_progress()

        print(f"\n[{time.strftime('%H:%M:%S')}] Status:")
        print(f"  Log size: {log_mb:.1f} MB ({log_lines} lines)")

        if latest_ckpt:
            print(f"  Latest checkpoint: {latest_ckpt}")
        else:
            print(f"  Checkpoints: None yet (still in alpha/feature phase)")

        if progress:
            print(f"  PPO Update: {progress.get('update', 'N/A')}")
            print(f"  Val IR: {progress.get('val_ir', 'N/A')}")
        else:
            print(f"  PPO Progress: Not started yet")

        print(f"\nPhase: ", end="")
        if not latest_ckpt:
            print("ALPHA WALK-FORWARD (building alpha scores...)")
        elif not progress:
            print("INITIALIZING PPO (setting up model...)")
        else:
            update = progress.get('update', 0)
            if update < 100:
                print(f"PPO TRAINING (update {update}/15000)")
            else:
                print(f"PPO TRAINING (update {update}/15000 - {100*update/15000:.1f}% complete)")

        time.sleep(30)

if __name__ == "__main__":
    main()
