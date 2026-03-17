"""
vram_sweep.py - Find optimal (num_envs, minibatch_size) for alpha_v5.

Sweeps a grid of configs, running 25 PPO updates each (3 warmup + 22 timed),
and stops when peak VRAM hits 90% of GPU capacity or OOM is encountered.

Usage:
    cd C:/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1
    .venv/Scripts/python scripts/vram_sweep.py
"""
from __future__ import annotations

import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch

from sp500_rl.config import RunConfig, apply_fold
from sp500_rl.data.loaders import load_canonical_data
from sp500_rl.evaluation import snapshots_in_range
from sp500_rl.features import build_feature_store
from sp500_rl.simulator import MonthlySimulator
from sp500_rl.training.ppo import train_ppo
from sp500_rl.utils.seeding import seed_everything

# -- GPU hog killer -----------------------------------------------------------
_KILL_TARGETS = [
    "Overwatch.exe",
    "wallpaper32.exe", "wallpaper64.exe", "ui32.exe",
    "chrome.exe", "msedge.exe", "msedgewebview2.exe",
    "Discord.exe", "Notion.exe", "Spotify.exe", "ChatGPT.exe",
    "Copilot.exe", "Termius.exe", "PhoneExperienceHost.exe",
    "steamwebhelper.exe", "GameOverlayUI.exe",
    "NVIDIA Overlay.exe", "GameBar.exe", "XboxGameBarSpotify.exe",
    "GameBarFTServer.exe", "EdgeGameAssist.exe",
    "CrosshairX.exe", "ollama.exe", "ollamarunner.exe",
]


def _kill_gpu_hogs() -> None:
    """Kill known GPU-consuming background processes to free VRAM."""
    print("\n-- Clearing GPU memory ---------------------------------------------")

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

    time.sleep(3)

    if torch.cuda.is_available():
        vram_after = torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
        freed = vram_before - vram_after
        free_now = torch.cuda.mem_get_info()[0]
        print(f"  VRAM freed:    {freed // 1024**2} MB")
        print(f"  VRAM free now: {free_now // 1024**2} MB / {torch.cuda.mem_get_info()[1] // 1024**2} MB")
    print("--------------------------------------------------------------------\n")


# -- sweep configuration ------------------------------------------------------
CONFIG_PATH = "configs/alpha_v5.json"

# Phase 1: num_envs sweep at safe batch=640 (no OOM risk)
# Phase 2: same grid with torch.compile=True to measure compile speedup
# Grid ordered by increasing num_envs; compile variants appended at end
# (num_envs, minibatch_size, enable_compile)
SWEEP_GRID = [
    (32,  640, False),   # step 0: baseline (known 872 samp/s, 7504 MB)
    (48,  640, False),   # step 1
    (64,  640, False),   # step 2
    (96,  640, False),   # step 3
    (128, 640, False),   # step 4
    (192, 640, False),   # step 5
    (256, 640, False),   # step 6
    # compile variants at the best no-compile envs sizes
    (32,  640, True),    # step 7: compile baseline
    (64,  640, True),    # step 8: compile mid
    (128, 640, True),    # step 9: compile high
]

WARMUP        = 3
BENCH_UPDATES = 22
TOTAL_UPDATES = WARMUP + BENCH_UPDATES   # = 25
VRAM_TARGET_PCT = 0.90


# -- result dataclass ---------------------------------------------------------
class StepResult:
    def __init__(
        self,
        num_envs: int,
        minibatch: int,
        compile: bool,
        samples_per_update: int,
        sec_per_update: float,
        samples_per_sec: float,
        peak_vram_mb: float,
        total_vram_mb: float,
        rollout_frac: float,
        optimizer_frac: float,
        status: str,
    ) -> None:
        self.num_envs           = num_envs
        self.minibatch          = minibatch
        self.compile            = compile
        self.samples_per_update = samples_per_update
        self.sec_per_update     = sec_per_update
        self.samples_per_sec    = samples_per_sec
        self.peak_vram_mb       = peak_vram_mb
        self.total_vram_mb      = total_vram_mb
        self.rollout_frac       = rollout_frac
        self.optimizer_frac     = optimizer_frac
        self.status             = status  # "OK", "THRESHOLD", "OOM"

    @property
    def vram_pct(self) -> float:
        return self.peak_vram_mb / max(self.total_vram_mb, 1.0) * 100.0


# -- helpers ------------------------------------------------------------------
def _gpu_info() -> tuple[int, int, str]:
    """Return (free_mb, total_mb, gpu_name). Returns (0, 0, 'CPU') if no CUDA."""
    if not torch.cuda.is_available():
        return 0, 0, "CPU"
    free_b, total_b = torch.cuda.mem_get_info()
    name = torch.cuda.get_device_name(0)
    return free_b // 1024 ** 2, total_b // 1024 ** 2, name


def _run_step(
    cfg_base: RunConfig,
    num_envs: int,
    minibatch: int,
    enable_compile: bool,
    train_snaps: list,
    val_snaps: list,
    simulator_factory,
) -> StepResult:
    """Run one sweep step. Returns StepResult with status='OOM' on GPU OOM."""
    samples_per_update = num_envs * cfg_base.rollout_steps

    cfg = cfg_base.model_copy(update={
        "num_envs":                    num_envs,
        "minibatch_size":              minibatch,
        "enable_compile":              enable_compile,
        "total_updates":               TOTAL_UPDATES,
        "eval_every_updates":          9_999,
        "early_stop_patience_evals":   9_999,
        "benchmark_record_gpu_memory": True,
    })

    # Reset VRAM tracking before each step
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    _, total_mb, _ = _gpu_info()

    try:
        simulator = simulator_factory(cfg)
        result = train_ppo(
            config=cfg,
            simulator=simulator,
            train_snaps=train_snaps,
            val_snaps=val_snaps,
            checkpoint_dir=None,
            progress_path=None,
            control_dir=None,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return StepResult(
            num_envs=num_envs,
            minibatch=minibatch,
            compile=enable_compile,
            samples_per_update=samples_per_update,
            sec_per_update=0.0,
            samples_per_sec=0.0,
            peak_vram_mb=0.0,
            total_vram_mb=float(total_mb),
            rollout_frac=0.0,
            optimizer_frac=0.0,
            status="OOM",
        )

    bm = result.bench_metrics
    history = result.history

    update_times = [h["update_time_sec"] for h in history[WARMUP:]]
    sec_per_update = statistics.mean(update_times) if update_times else 0.0

    rollout_frac   = bm["rollout_time_sec"]  / max(bm["wall_time_sec"], 1e-9)
    optimizer_frac = bm["optimizer_time_sec"] / max(bm["wall_time_sec"], 1e-9)

    return StepResult(
        num_envs=num_envs,
        minibatch=minibatch,
        compile=enable_compile,
        samples_per_update=samples_per_update,
        sec_per_update=sec_per_update,
        samples_per_sec=bm.get("samples_per_sec", 0.0),
        peak_vram_mb=bm.get("peak_gpu_mem_mb", 0.0),
        total_vram_mb=float(total_mb),
        rollout_frac=rollout_frac,
        optimizer_frac=optimizer_frac,
        status="OK",
    )


def _print_table(results: list[StepResult], threshold_mb: float) -> None:
    header = (
        f"  {'envs':>4}  {'batch':>5}  {'compile':>7}  {'samp/upd':>10}  "
        f"{'sec/upd':>8}  {'samp/sec':>9}  {'peak VRAM':>14}  status"
    )
    rule = "  " + "-" * (len(header) - 2)
    print(header)
    print(rule)
    for r in results:
        cmp = "yes" if r.compile else "no"
        if r.status == "OOM":
            row = (
                f"  {r.num_envs:>4}  {r.minibatch:>5}  {cmp:>7}  "
                f"{'--':>10}  {'--':>8}  {'--':>9}  "
                f"{'OOM':>14}  OOM"
            )
        else:
            vram_str = f"{r.peak_vram_mb:,.0f} MB  {r.vram_pct:.0f}%"
            flag = " *" if r.peak_vram_mb >= threshold_mb else ""
            row = (
                f"  {r.num_envs:>4}  {r.minibatch:>5}  {cmp:>7}  "
                f"{r.samples_per_update:>10,}  "
                f"{r.sec_per_update:>7.1f}s  "
                f"{r.samples_per_sec:>9,.0f}  "
                f"{vram_str:>14}  "
                f"{r.status}{flag}"
            )
        print(row)


def _find_optimal(results: list[StepResult], threshold_mb: float) -> StepResult | None:
    """Highest samples/sec among OK results below VRAM threshold."""
    candidates = [r for r in results if r.status == "OK" and r.peak_vram_mb < threshold_mb]
    if not candidates:
        return None
    return max(candidates, key=lambda r: r.samples_per_sec)


# -- main ---------------------------------------------------------------------
def main() -> None:
    _kill_gpu_hogs()

    # Auto-detect VRAM
    _, total_mb, gpu_name = _gpu_info()
    threshold_mb = total_mb * VRAM_TARGET_PCT if total_mb > 0 else float("inf")

    print("=" * 60)
    print("  VRAM Sweep  --  alpha_v5")
    print(f"  target: {VRAM_TARGET_PCT*100:.0f}%  =  {threshold_mb:,.0f} MB")
    print("=" * 60)
    print()
    if total_mb > 0:
        print(f"  GPU: {gpu_name}  |  {total_mb:,} MB total  |  threshold {threshold_mb:,.0f} MB")
    else:
        print("  WARNING: No CUDA GPU detected - VRAM tracking unavailable")
    print()

    # Load base config and data (once, reused across all steps)
    print(f"  Loading config from {CONFIG_PATH} ...")
    cfg_base = RunConfig.from_path(CONFIG_PATH)
    cfg_base = apply_fold(cfg_base)
    seed_everything(cfg_base.seed)

    print(f"\n  {'Data & features':<38}", end=" ", flush=True)
    t0 = time.perf_counter()
    data = load_canonical_data(cfg_base.data_dir, require_manifest=True)
    feature_store = build_feature_store(
        data,
        n_eligible=cfg_base.n_eligible,
        use_regime_embedding=cfg_base.use_regime_embedding,
        sequence_lookback=cfg_base.sequence_lookback,
    )
    train_snaps = snapshots_in_range(feature_store, cfg_base.train_start, cfg_base.train_end)
    val_snaps   = snapshots_in_range(feature_store, cfg_base.val_start,   cfg_base.val_end)
    print(f"done  ({time.perf_counter() - t0:.1f}s)")
    print(f"    train snapshots : {len(train_snaps)}")
    print(f"    val snapshots   : {len(val_snaps)}")

    def simulator_factory(cfg: RunConfig) -> MonthlySimulator:
        return MonthlySimulator(data=data, features=feature_store, config=cfg)

    # Run sweep
    print()
    print(f"  Running {len(SWEEP_GRID)} configs x {TOTAL_UPDATES} updates each ...")
    print(f"  Stop condition: peak VRAM >= {threshold_mb:,.0f} MB or OOM")
    print()

    results: list[StepResult] = []

    for step_i, (num_envs, minibatch, enable_compile) in enumerate(SWEEP_GRID):
        samples_per_update = num_envs * cfg_base.rollout_steps
        cmp_tag = " compile=ON" if enable_compile else ""
        print(
            f"  Step {step_i:>2}  envs={num_envs:<3}  batch={minibatch:<4}{cmp_tag}  "
            f"samp/upd={samples_per_update:,}",
            end=" ... ",
            flush=True,
        )
        t_step = time.perf_counter()

        r = _run_step(
            cfg_base=cfg_base,
            num_envs=num_envs,
            minibatch=minibatch,
            enable_compile=enable_compile,
            train_snaps=train_snaps,
            val_snaps=val_snaps,
            simulator_factory=simulator_factory,
        )
        elapsed = time.perf_counter() - t_step

        if r.status == "OOM":
            print(f"OOM  ({elapsed:.0f}s)")
            results.append(r)
            print()
            _print_table(results, threshold_mb)
            print()
            print(f"\n  OOM at num_envs={num_envs}, minibatch={minibatch} - stopping sweep")
            break

        exceeded = r.peak_vram_mb >= threshold_mb
        r.status = "THRESHOLD" if exceeded else "OK"

        print(
            f"{r.peak_vram_mb:,.0f} MB  {r.vram_pct:.0f}%  "
            f"{r.sec_per_update:.1f}s/upd  "
            f"{r.samples_per_sec:,.0f} samp/s  ({elapsed:.0f}s)"
        )
        results.append(r)

        # Print running table after every step so progress is visible
        print()
        _print_table(results, threshold_mb)
        print()

        if exceeded:
            print(f"\n  VRAM threshold reached - stopping sweep")
            break

    # Summary table
    print()
    print("=" * 60)
    print("  Results")
    print("=" * 60)
    print()
    _print_table(results, threshold_mb)
    print()

    # Optimal config
    optimal = _find_optimal(results, threshold_mb)
    if optimal is None:
        print("  No valid config found below VRAM threshold.")
    else:
        print("=" * 60)
        print(
            f"  OPTIMAL: num_envs={optimal.num_envs}, minibatch_size={optimal.minibatch}"
            f"  |  {optimal.peak_vram_mb:,.0f} MB  {optimal.vram_pct:.0f}%"
            f"  |  {optimal.samples_per_sec:,.0f} samp/sec"
        )
        print("=" * 60)
        print()
        print("  Recommended snippet for configs/alpha_v5.json:")
        print()
        print(f'    "num_envs": {optimal.num_envs},')
        print(f'    "minibatch_size": {optimal.minibatch},')
        print()

    # Rollout vs optimizer breakdown for completed steps
    ok_results = [r for r in results if r.status in ("OK", "THRESHOLD")]
    if ok_results:
        print("  Timing breakdown (rollout% / optimizer%):")
        for r in ok_results:
            print(
                f"    envs={r.num_envs:<3}  batch={r.minibatch:<4}  "
                f"rollout {r.rollout_frac*100:.0f}%  "
                f"optimizer {r.optimizer_frac*100:.0f}%"
            )
        print()


if __name__ == "__main__":
    main()
