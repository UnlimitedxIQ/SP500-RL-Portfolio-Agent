"""
benchmark.py — measure real update speed before the overnight run.

Usage:
    cd C:/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1
    .venv/Scripts/python benchmark.py

Runs 25 PPO updates (3 warmup + 22 timed) against real data/features,
then times one full validation pass.  Prints a clean ETA summary.
"""
from __future__ import annotations

import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

# ── project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent / "src"))

# ── GPU hog killer ────────────────────────────────────────────────────────────
# Processes known to consume VRAM on this machine.
# Does NOT kill: WindowsTerminal, python, explorer, or NVIDIA drivers.
_KILL_TARGETS = [
    # Games
    "Overwatch.exe",
    # Wallpaper Engine
    "wallpaper32.exe",
    "wallpaper64.exe",
    "ui32.exe",
    # Browsers
    "chrome.exe",
    "msedge.exe",
    "msedgewebview2.exe",
    # Apps
    "Discord.exe",
    "Notion.exe",
    "Spotify.exe",
    "ChatGPT.exe",
    "Copilot.exe",
    "Termius.exe",
    "PhoneExperienceHost.exe",
    # Steam (keep Steam.exe itself so we don't break game licenses, kill helpers)
    "steamwebhelper.exe",
    "GameOverlayUI.exe",
    # NVIDIA / Xbox overlays
    "NVIDIA Overlay.exe",
    "GameBar.exe",
    "XboxGameBarSpotify.exe",
    "GameBarFTServer.exe",
    "EdgeGameAssist.exe",
    # Misc GPU consumers
    "CrosshairX.exe",
    "ollama.exe",
    "ollamarunner.exe",
]


def _kill_gpu_hogs() -> None:
    """Kill known GPU-consuming background processes, free VRAM before training."""
    import torch

    print("\n── Clearing GPU memory ──────────────────────────────────────────")

    vram_before = 0
    if torch.cuda.is_available():
        vram_before = torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
        print(f"  VRAM in use before: {vram_before // 1024**2} MB")

    killed, skipped = [], []
    for proc in _KILL_TARGETS:
        result = subprocess.run(
            ["taskkill", "/F", "/IM", proc],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            killed.append(proc)
        else:
            skipped.append(proc)

    if killed:
        print(f"  Killed  ({len(killed)}): {', '.join(killed)}")
    print(f"  Not running ({len(skipped)}): {', '.join(skipped)}")

    # Give Windows time to release GPU memory back to the pool
    time.sleep(3)

    if torch.cuda.is_available():
        vram_after = torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
        freed = vram_before - vram_after
        free_now = torch.cuda.mem_get_info()[0]
        print(f"  VRAM freed:  {freed // 1024**2} MB")
        print(f"  VRAM free now: {free_now // 1024**2} MB / {torch.cuda.mem_get_info()[1] // 1024**2} MB")
    print("─────────────────────────────────────────────────────────────────\n")

from sp500_rl.config import RunConfig, apply_fold
from sp500_rl.data.loaders import load_canonical_data
from sp500_rl.evaluation import snapshots_in_range
from sp500_rl.features import build_feature_store
from sp500_rl.simulator import MonthlySimulator
from sp500_rl.training.ppo import evaluate_validation_metrics, train_ppo
from sp500_rl.utils.seeding import seed_everything

# ── settings ──────────────────────────────────────────────────────────────────
CONFIG_PATH   = "configs/alpha_v4.json"
WARMUP        = 3        # updates discarded before timing starts
BENCH_UPDATES = 22       # timed updates
TOTAL_UPDATES = WARMUP + BENCH_UPDATES   # = 25
FULL_RUN_UPDATES = 8000
EVALS_IN_FULL_RUN = FULL_RUN_UPDATES // 200  # = 40

# ── helpers ───────────────────────────────────────────────────────────────────
def _hms(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}h {m:02d}m {s:02d}s"


def _bar(pct: float, width: int = 30) -> str:
    filled = round(pct / 100 * width)
    return "[" + "█" * filled + "░" * (width - filled) + f"] {pct:.0f}%"


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 60)
    print("  alpha_v4  —  pre-flight speed benchmark")
    print("=" * 60)

    _kill_gpu_hogs()

    # 1. Load config, override for short bench run
    cfg = RunConfig.from_path(CONFIG_PATH)
    cfg = apply_fold(cfg)
    cfg = cfg.model_copy(update={
        "total_updates":             TOTAL_UPDATES,
        "eval_every_updates":        9_999,   # suppress validation inside loop
        "early_stop_patience_evals": 9_999,
        "benchmark_record_gpu_memory": True,
    })
    seed_everything(cfg.seed)

    print(f"\n{'Data & features':.<40}", end=" ", flush=True)
    t0 = time.perf_counter()
    data = load_canonical_data(cfg.data_dir, require_manifest=True)
    feature_store = build_feature_store(
        data,
        n_eligible=cfg.n_eligible,
        use_regime_embedding=cfg.use_regime_embedding,
        sequence_lookback=cfg.sequence_lookback,
    )
    train_snaps = snapshots_in_range(feature_store, cfg.train_start, cfg.train_end)
    val_snaps   = snapshots_in_range(feature_store, cfg.val_start,   cfg.val_end)
    test_snaps  = snapshots_in_range(feature_store, cfg.test_start,  cfg.test_end)
    startup_sec = time.perf_counter() - t0
    print(f"done  ({startup_sec:.1f}s)")
    print(f"  train snapshots : {len(train_snaps)}")
    print(f"  val snapshots   : {len(val_snaps)}")
    print(f"  test snapshots  : {len(test_snaps)}")

    simulator = MonthlySimulator(data=data, features=feature_store, config=cfg)

    # 2. Run TOTAL_UPDATES updates, no validation
    print(f"\n{'Training speed  (25 updates)':.<40}", end=" ", flush=True)
    t0 = time.perf_counter()
    result = train_ppo(
        config=cfg,
        simulator=simulator,
        train_snaps=train_snaps,
        val_snaps=val_snaps,
        checkpoint_dir=None,
        progress_path=None,
        control_dir=None,
    )
    bench_wall = time.perf_counter() - t0
    print(f"done  ({bench_wall:.1f}s)")

    bm = result.bench_metrics
    history = result.history   # list of dicts, one per update

    # Per-update times (skip warmup)
    update_times = [h["update_time_sec"] for h in history[WARMUP:]]
    avg_upd   = statistics.mean(update_times)
    med_upd   = statistics.median(update_times)
    stdev_upd = statistics.stdev(update_times) if len(update_times) > 1 else 0.0

    rollout_frac   = bm["rollout_time_sec"]   / max(bm["wall_time_sec"], 1e-9)
    bootstrap_frac = bm["bootstrap_time_sec"] / max(bm["wall_time_sec"], 1e-9)
    optimize_frac  = bm["optimizer_time_sec"] / max(bm["wall_time_sec"], 1e-9)

    print(f"\n  sec / update   mean  {avg_upd:.2f}s   median {med_upd:.2f}s   σ {stdev_upd:.3f}s")
    print(f"  breakdown      rollout {rollout_frac*100:.0f}%  "
          f"bootstrap {bootstrap_frac*100:.0f}%  "
          f"optimizer {optimize_frac*100:.0f}%")
    samples_per_sec = bm.get("samples_per_sec", 0.0)
    print(f"  samples / sec  {samples_per_sec:,.0f}")
    if bm.get("peak_gpu_mem_mb", 0.0) > 0:
        print(f"  peak VRAM      {bm['peak_gpu_mem_mb']:.0f} MB  "
              f"({bm['peak_gpu_mem_mb']/1024:.2f} GB)")

    # 3. Time one full validation pass
    print(f"\n{'Validation speed  (1 full pass)':.<40}", end=" ", flush=True)
    import torch
    device = torch.device(cfg.device)
    t0 = time.perf_counter()
    evaluate_validation_metrics(
        model=result.model,
        simulator=simulator,
        snapshots=val_snaps,
        device=device,
        k_select=cfg.k_select,
    )
    val_sec = time.perf_counter() - t0
    print(f"done  ({val_sec:.1f}s)")

    # 4. ETA calculation
    print("\n" + "=" * 60)
    print("  ETA  —  full 8 000-update run")
    print("=" * 60)

    train_est  = FULL_RUN_UPDATES * avg_upd
    val_est    = EVALS_IN_FULL_RUN * val_sec
    total_est  = startup_sec + train_est + val_est

    # Optimistic (median - 1σ) / pessimistic (mean + 1σ)
    opt_upd    = max(med_upd - stdev_upd, avg_upd * 0.85)
    pess_upd   = avg_upd + stdev_upd
    opt_est    = startup_sec + FULL_RUN_UPDATES * opt_upd + val_est
    pess_est   = startup_sec + FULL_RUN_UPDATES * pess_upd + val_est

    print(f"\n  startup (data + features)  {startup_sec/60:.1f} min")
    print(f"  training  8 000 × {avg_upd:.2f}s     {_hms(train_est)}")
    print(f"  validation  40 × {val_sec:.1f}s       {_hms(val_est)}")
    print(f"\n  ─────────────────────────────────────────")
    print(f"  OPTIMISTIC                  {_hms(opt_est)}")
    print(f"  EXPECTED                    {_hms(total_est)}")
    print(f"  PESSIMISTIC                 {_hms(pess_est)}")
    print(f"  ─────────────────────────────────────────")

    # Early-stop scenario (patience=10, eval_every=200 → stops at update 2000+)
    best_case_updates = 200 * (10 + 1)   # 11 evals = update 2200
    early_stop_est = startup_sec + best_case_updates * avg_upd + 11 * val_sec
    print(f"\n  Early-stop best case (update ~2200)  {_hms(early_stop_est)}")

    print()


if __name__ == "__main__":
    main()
