from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .data_loader import get_project_config, get_runs_dir, _resolve_project_root


_running_processes: dict[str, subprocess.Popen] = {}


def start_run(
    project_id: str,
    config_name: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = get_project_config(project_id)
    if cfg is None:
        return {"ok": False, "message": f"Project '{project_id}' not found"}

    project_root = _resolve_project_root(cfg)
    configs_dir = project_root / cfg.get("configs_dir", "configs")
    config_path = configs_dir / f"{config_name}.json"

    if not config_path.exists():
        return {"ok": False, "message": f"Config '{config_name}' not found at {config_path}"}

    if overrides:
        base_config = json.loads(config_path.read_text(encoding="utf-8"))
        base_config.update(overrides)
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", dir=str(configs_dir),
            delete=False, prefix=f"{config_name}_override_",
        )
        json.dump(base_config, tmp, indent=2)
        tmp.close()
        effective_config_path = tmp.name
        run_id = base_config.get("run_id", config_name)
    else:
        effective_config_path = str(config_path)
        base_config = json.loads(config_path.read_text(encoding="utf-8"))
        run_id = base_config.get("run_id", config_name)

    cmd_template = cfg.get("run_command", "python run_experiment.py --config {config_path}")
    cmd = cmd_template.replace("{config_path}", effective_config_path)

    try:
        cmd_parts = shlex.split(cmd, posix=(sys.platform != "win32"))
        proc = subprocess.Popen(
            cmd_parts,
            cwd=str(project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        _running_processes[run_id] = proc
        return {
            "ok": True,
            "message": f"Started run '{run_id}' (PID {proc.pid})",
            "data": {"run_id": run_id, "pid": proc.pid},
        }
    except Exception as exc:
        return {"ok": False, "message": str(exc)}


def pause_run(project_id: str, run_id: str) -> dict[str, Any]:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return {"ok": False, "message": f"Project '{project_id}' not found"}

    control_dir = runs_dir / run_id / "control"
    control_dir.mkdir(parents=True, exist_ok=True)
    pause_flag = control_dir / "pause.flag"

    if pause_flag.exists():
        return {"ok": False, "message": f"Run '{run_id}' is already paused"}

    from datetime import datetime, timezone
    pause_flag.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
    return {"ok": True, "message": f"Pause requested for '{run_id}'"}


def resume_run(project_id: str, run_id: str) -> dict[str, Any]:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return {"ok": False, "message": f"Project '{project_id}' not found"}

    pause_flag = runs_dir / run_id / "control" / "pause.flag"
    if not pause_flag.exists():
        return {"ok": False, "message": f"Run '{run_id}' is not paused"}

    pause_flag.unlink()
    return {"ok": True, "message": f"Resume requested for '{run_id}'"}


def stop_run(project_id: str, run_id: str) -> dict[str, Any]:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return {"ok": False, "message": f"Project '{project_id}' not found"}

    pid_file = runs_dir / run_id / "pid.txt"
    if not pid_file.exists():
        if run_id in _running_processes:
            proc = _running_processes.pop(run_id)
            proc.terminate()
            return {"ok": True, "message": f"Terminated tracked process for '{run_id}'"}
        return {"ok": False, "message": f"No PID file found for '{run_id}'"}

    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return {"ok": False, "message": f"Invalid PID file for '{run_id}'"}

    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], check=True, capture_output=True)
        else:
            os.kill(pid, signal.SIGTERM)
        _running_processes.pop(run_id, None)
        return {"ok": True, "message": f"Stopped run '{run_id}' (PID {pid})"}
    except (ProcessLookupError, PermissionError, subprocess.CalledProcessError) as exc:
        return {"ok": False, "message": f"Failed to stop PID {pid}: {exc}"}


def get_gpu_info() -> dict[str, Any]:
    try:
        import torch
        if not torch.cuda.is_available():
            return {"available": False}

        device = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(device)
        used = total - free
        props = torch.cuda.get_device_properties(device)

        return {
            "available": True,
            "name": props.name,
            "vram_total_mb": total // (1024 * 1024),
            "vram_used_mb": used // (1024 * 1024),
            "vram_free_mb": free // (1024 * 1024),
            "utilization_pct": 0.0,
            "temperature_c": 0,
        }
    except Exception:
        return _get_gpu_info_nvidia_smi()


def _get_gpu_info_nvidia_smi() -> dict[str, Any]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return {"available": False}

        line = result.stdout.strip().split("\n")[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "available": True,
            "name": parts[0],
            "vram_total_mb": int(parts[1]),
            "vram_used_mb": int(parts[2]),
            "vram_free_mb": int(parts[3]),
            "utilization_pct": float(parts[4]),
            "temperature_c": int(parts[5]),
        }
    except Exception:
        return {"available": False}
