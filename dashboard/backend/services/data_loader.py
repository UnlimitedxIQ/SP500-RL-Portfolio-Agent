from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

_DASHBOARD_DIR = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = _DASHBOARD_DIR.parent
_PROJECTS_FILE = _DASHBOARD_DIR / "projects.json"


def _load_projects_registry() -> dict[str, Any]:
    if not _PROJECTS_FILE.exists():
        return {}
    return json.loads(_PROJECTS_FILE.read_text(encoding="utf-8"))


def _resolve_project_root(project_cfg: dict[str, Any]) -> Path:
    root = project_cfg.get("root", ".")
    if root == ".":
        return _PROJECT_ROOT
    return Path(root).resolve()


def list_projects() -> list[dict[str, Any]]:
    registry = _load_projects_registry()
    results = []
    for pid, cfg in registry.items():
        project_root = _resolve_project_root(cfg)
        runs_dir = project_root / cfg.get("runs_dir", "runs")
        runs = _list_run_dirs(runs_dir)
        active = sum(1 for r in runs if _get_run_state(runs_dir / r) == "running")
        results.append({
            "id": pid,
            "name": cfg.get("name", pid),
            "description": cfg.get("description", ""),
            "runs_count": len(runs),
            "active_runs": active,
            "strategies": cfg.get("strategies", []),
        })
    return results


def get_project_config(project_id: str) -> dict[str, Any] | None:
    registry = _load_projects_registry()
    return registry.get(project_id)


def get_project_root(project_id: str) -> Path | None:
    cfg = get_project_config(project_id)
    if cfg is None:
        return None
    return _resolve_project_root(cfg)


def get_runs_dir(project_id: str) -> Path | None:
    cfg = get_project_config(project_id)
    if cfg is None:
        return None
    root = _resolve_project_root(cfg)
    return root / cfg.get("runs_dir", "runs")


def _is_process_alive(pid: int) -> bool:
    try:
        if os.name == "nt":
            import subprocess
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True, text=True, timeout=5,
            )
            return str(pid) in result.stdout
        else:
            os.kill(pid, 0)
            return True
    except (OSError, subprocess.TimeoutExpired):
        return False


def _check_stale_running(run_dir: Path, state: str) -> str:
    if state != "running":
        return state
    pid_file = run_dir / "pid.txt"
    if not pid_file.exists():
        return state
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return state
    if not _is_process_alive(pid):
        return "stopped"
    return state


def _list_run_dirs(runs_dir: Path) -> list[str]:
    if not runs_dir.exists():
        return []
    return sorted(
        d.name for d in runs_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )


def _get_run_state(run_dir: Path) -> str:
    progress_path = run_dir / "live_progress.json"
    if not progress_path.exists():
        if (run_dir / "summary_metrics.json").exists():
            return "completed"
        return "unknown"
    try:
        data = json.loads(progress_path.read_text(encoding="utf-8"))
        state = str(data.get("state", "unknown"))
        return _check_stale_running(run_dir, state)
    except Exception:
        logger.exception("Error reading run state from %s", progress_path)
        return "unknown"


def list_runs(project_id: str) -> list[dict[str, Any]]:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None or not runs_dir.exists():
        return []

    results = []
    for run_name in _list_run_dirs(runs_dir):
        run_dir = runs_dir / run_name
        progress = _read_json(run_dir / "live_progress.json")
        summary_exists = (run_dir / "summary_metrics.json").exists()
        control_dir = run_dir / "control"
        pause_flag = control_dir / "pause.flag"

        state = str(progress.get("state", "unknown")) if progress else "unknown"
        if state == "unknown" and summary_exists:
            state = "completed"
        state = _check_stale_running(run_dir, state)

        results.append({
            "run_id": run_name,
            "fold_id": str(progress.get("fold_id", "")) if progress else "",
            "seed": progress.get("seed") if progress else None,
            "state": state,
            "update": int(progress.get("update", progress.get("updates_run", 0))) if progress else 0,
            "total_updates": int(progress.get("total_updates", 0)) if progress else 0,
            "progress_pct": float(progress.get("progress_pct", 0.0)) if progress else 0.0,
            "best_val_ir": progress.get("best_val_ir") if progress else None,
            "last_val_ir": progress.get("last_val_ir") if progress else None,
            "last_val_active_cagr": progress.get("last_val_active_cagr") if progress else None,
            "last_val_maxdd": progress.get("last_val_maxdd") if progress else None,
            "no_improve_count": int(progress.get("no_improve_count", 0)) if progress else 0,
            "stop_reason": str(progress.get("stop_reason", "")) if progress else "",
            "started_at_utc": str(progress.get("started_at_utc", "")) if progress else "",
            "last_update_utc": str(progress.get("last_update_utc", "")) if progress else "",
            "completed_at_utc": str(progress.get("completed_at_utc", "")) if progress else "",
            "has_summary": summary_exists,
            "has_control_dir": control_dir.exists(),
            "is_paused": pause_flag.exists(),
        })
    return results


def get_run_detail(project_id: str, run_id: str) -> dict[str, Any] | None:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return None
    run_dir = runs_dir / run_id
    if not run_dir.exists():
        return None

    progress = _read_json(run_dir / "live_progress.json")
    config = _read_json(run_dir / "config.json")
    summary = _read_json(run_dir / "summary_metrics.json")

    state = str(progress.get("state", "unknown")) if progress else "unknown"
    if state == "unknown" and summary:
        state = "completed"
    state = _check_stale_running(run_dir, state)

    strategies_available = _detect_strategies(run_dir)

    # Fall back to live_progress data when config.json doesn't exist
    effective_config = config if config else progress if progress else {}

    return {
        "run_id": run_id,
        "fold_id": str(progress.get("fold_id", config.get("fold_id", ""))) if progress else config.get("fold_id", ""),
        "seed": (progress or config or {}).get("seed"),
        "state": state,
        "config": effective_config,
        "summary_metrics": summary,
        "progress": progress,
        "strategies_available": strategies_available,
    }


def get_training_history(project_id: str, run_id: str) -> list[dict[str, Any]]:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return []
    csv_path = runs_dir / run_id / "validation_history.csv"
    if not csv_path.exists():
        return []
    try:
        df = pd.read_csv(csv_path)
        return df.to_dict(orient="records")
    except Exception:
        logger.exception("Error reading training history from %s", csv_path)
        return []


def get_strategy_data(
    project_id: str, run_id: str, strategy: str
) -> dict[str, Any] | None:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return None
    base = runs_dir / run_id / strategy
    if not base.exists():
        return None

    returns = _read_csv_records(base / "returns_monthly.csv")
    weights = _read_csv_records(base / "weights_monthly.csv")
    projection = _read_csv_records(base / "projection_log.csv")

    summary = _read_json(runs_dir / run_id / "summary_metrics.json")
    strat_metrics = summary.get(strategy, {}) if summary else {}

    return {
        "strategy": strategy,
        "metrics": {
            "cagr": strat_metrics.get("cagr", 0.0),
            "ir": strat_metrics.get("ir", 0.0),
            "max_drawdown": strat_metrics.get("max_drawdown", 0.0),
            "mean_turnover": strat_metrics.get("mean_turnover", 0.0),
            "total_cost": strat_metrics.get("total_cost", 0.0),
        },
        "returns": returns,
        "weights": weights,
        "projection": projection,
    }


def get_rebalance_detail(
    project_id: str, run_id: str, strategy: str, date: str
) -> list[dict[str, Any]]:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return []
    parquet_path = runs_dir / run_id / strategy / "rebalance_detail" / f"{date}.parquet"
    if not parquet_path.exists():
        return []
    try:
        df = pd.read_parquet(parquet_path)
        return df.to_dict(orient="records")
    except Exception:
        logger.exception("Error reading rebalance parquet from %s", parquet_path)
        return []


def list_rebalance_dates(
    project_id: str, run_id: str, strategy: str
) -> list[str]:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return []
    detail_dir = runs_dir / run_id / strategy / "rebalance_detail"
    if not detail_dir.exists():
        return []
    return sorted(f.stem for f in detail_dir.glob("*.parquet"))


def list_configs(project_id: str) -> list[dict[str, Any]]:
    cfg = get_project_config(project_id)
    if cfg is None:
        return []
    root = _resolve_project_root(cfg)
    configs_dir = root / cfg.get("configs_dir", "configs")
    if not configs_dir.exists():
        return []

    results = []
    for f in sorted(configs_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        results.append({
            "name": f.stem,
            "path": str(f),
            "config": data,
        })
    return results


def get_live_progress(project_id: str, run_id: str) -> dict[str, Any] | None:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return None
    progress_path = runs_dir / run_id / "live_progress.json"
    return _read_json(progress_path)


def get_runs_index(project_id: str) -> list[dict[str, Any]]:
    cfg = get_project_config(project_id)
    if cfg is None:
        return []
    root = _resolve_project_root(cfg)
    index_path = root / cfg.get("runs_index", "runs_index.parquet")
    if not index_path.exists():
        return []
    try:
        df = pd.read_parquet(index_path)
        return df.to_dict(orient="records")
    except Exception:
        logger.exception("Error reading runs index from %s", index_path)
        return []


def _detect_strategies(run_dir: Path) -> list[str]:
    known = [
        "ppo_policy", "benchmark_spy", "equal_weight_eligible",
        "momentum_12_1_topk", "low_vol_topk", "momentum_plus_vol_filter",
    ]
    found = []
    for s in known:
        if (run_dir / s).is_dir():
            found.append(s)
    return found


def _read_json(path: Path, retries: int = 2, delay: float = 0.1) -> dict[str, Any]:
    if not path.exists():
        return {}
    for attempt in range(retries + 1):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            if attempt < retries:
                logger.warning("JSONDecodeError reading %s (attempt %d/%d), retrying...", path, attempt + 1, retries + 1)
                time.sleep(delay)
            else:
                logger.exception("Failed to parse JSON from %s after %d attempts", path, retries + 1)
                return {}
        except Exception:
            logger.exception("Error reading %s", path)
            return {}
    return {}


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
        return df.to_dict(orient="records")
    except Exception:
        logger.exception("Error reading CSV from %s", path)
        return []
