from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..models import RunStartRequest
from ..services import data_loader, run_manager

router = APIRouter(prefix="/api/projects/{project_id}/runs", tags=["runs"])


@router.get("")
async def list_runs(project_id: str):
    cfg = data_loader.get_project_config(project_id)
    if cfg is None:
        raise HTTPException(404, f"Project '{project_id}' not found")
    return data_loader.list_runs(project_id)


@router.get("/{run_id}")
async def get_run(project_id: str, run_id: str):
    detail = data_loader.get_run_detail(project_id, run_id)
    if detail is None:
        raise HTTPException(404, f"Run '{run_id}' not found")
    return detail


@router.get("/{run_id}/history")
async def get_history(project_id: str, run_id: str):
    return {
        "run_id": run_id,
        "history": data_loader.get_training_history(project_id, run_id),
    }


@router.get("/{run_id}/strategy/{strategy}")
async def get_strategy(project_id: str, run_id: str, strategy: str):
    data = data_loader.get_strategy_data(project_id, run_id, strategy)
    if data is None:
        raise HTTPException(404, f"Strategy '{strategy}' not found for run '{run_id}'")
    return data


@router.get("/{run_id}/rebalance-dates/{strategy}")
async def get_rebalance_dates(project_id: str, run_id: str, strategy: str):
    return data_loader.list_rebalance_dates(project_id, run_id, strategy)


@router.get("/{run_id}/rebalance/{strategy}/{date}")
async def get_rebalance(project_id: str, run_id: str, strategy: str, date: str):
    records = data_loader.get_rebalance_detail(project_id, run_id, strategy, date)
    return {"date": date, "records": records}


@router.get("-index")
async def get_runs_index(project_id: str):
    cfg = data_loader.get_project_config(project_id)
    if cfg is None:
        raise HTTPException(404, f"Project '{project_id}' not found")
    return data_loader.get_runs_index(project_id)


@router.post("/start")
async def start_run(project_id: str, body: RunStartRequest):
    result = run_manager.start_run(project_id, body.config_name, body.overrides or None)
    if not result["ok"]:
        raise HTTPException(400, result["message"])
    return result


@router.post("/{run_id}/pause")
async def pause_run(project_id: str, run_id: str):
    result = run_manager.pause_run(project_id, run_id)
    if not result["ok"]:
        raise HTTPException(400, result["message"])
    return result


@router.post("/{run_id}/resume")
async def resume_run(project_id: str, run_id: str):
    result = run_manager.resume_run(project_id, run_id)
    if not result["ok"]:
        raise HTTPException(400, result["message"])
    return result


@router.post("/{run_id}/stop")
async def stop_run(project_id: str, run_id: str):
    result = run_manager.stop_run(project_id, run_id)
    if not result["ok"]:
        raise HTTPException(400, result["message"])
    return result
