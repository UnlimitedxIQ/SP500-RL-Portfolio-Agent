from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ProjectInfo(BaseModel):
    id: str
    name: str
    description: str
    runs_count: int
    active_runs: int
    strategies: list[str]


class RunSummary(BaseModel):
    run_id: str
    fold_id: str
    seed: int | None = None
    state: str
    update: int = 0
    total_updates: int = 0
    progress_pct: float = 0.0
    best_val_ir: float | None = None
    last_val_ir: float | None = None
    last_val_active_cagr: float | None = None
    last_val_maxdd: float | None = None
    no_improve_count: int = 0
    stop_reason: str = ""
    started_at_utc: str = ""
    last_update_utc: str = ""
    completed_at_utc: str = ""
    has_summary: bool = False
    has_control_dir: bool = False
    is_paused: bool = False


class RunDetail(BaseModel):
    run_id: str
    fold_id: str
    seed: int | None = None
    state: str
    config: dict[str, Any] = {}
    summary_metrics: dict[str, Any] = {}
    progress: dict[str, Any] = {}
    strategies_available: list[str] = []


class StrategyMetrics(BaseModel):
    cagr: float = 0.0
    ir: float = 0.0
    max_drawdown: float = 0.0
    mean_turnover: float = 0.0
    total_cost: float = 0.0


class StrategyData(BaseModel):
    strategy: str
    metrics: StrategyMetrics
    returns: list[dict[str, Any]] = []
    weights: list[dict[str, Any]] = []
    projection: list[dict[str, Any]] = []


class RebalanceDetail(BaseModel):
    date: str
    records: list[dict[str, Any]] = []


class TrainingHistory(BaseModel):
    run_id: str
    history: list[dict[str, Any]] = []


class ConfigInfo(BaseModel):
    name: str
    path: str
    config: dict[str, Any]


class GpuInfo(BaseModel):
    available: bool = False
    name: str = ""
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    vram_free_mb: int = 0
    utilization_pct: float = 0.0
    temperature_c: int = 0


class LiveProgress(BaseModel):
    run_id: str
    state: str
    update: int = 0
    total_updates: int = 0
    progress_pct: float = 0.0
    phase: str = ""
    phase_step: int = 0
    phase_total: int = 0
    progress_within_update_pct: float = 0.0
    best_val_ir: float | None = None
    last_val_ir: float | None = None
    avg_update_sec: float = 0.0
    samples_per_sec: float = 0.0
    samples_seen: int = 0
    lr_now: float = 0.0
    entropy_coef_now: float = 0.0
    pause_requested: bool = False
    device: str = ""
    amp_enabled: bool = False


class RunStartRequest(BaseModel):
    config_name: str
    overrides: dict[str, Any] = {}


class ApiResponse(BaseModel):
    ok: bool
    message: str = ""
    data: Any = None
