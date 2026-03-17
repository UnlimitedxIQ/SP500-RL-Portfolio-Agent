from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..services import data_loader

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.get("")
async def list_projects():
    return data_loader.list_projects()


@router.get("/{project_id}")
async def get_project(project_id: str):
    cfg = data_loader.get_project_config(project_id)
    if cfg is None:
        raise HTTPException(404, f"Project '{project_id}' not found")
    projects = data_loader.list_projects()
    match = next((p for p in projects if p["id"] == project_id), None)
    if match is None:
        raise HTTPException(404, f"Project '{project_id}' not found")
    return match


@router.get("/{project_id}/configs")
async def list_configs(project_id: str):
    cfg = data_loader.get_project_config(project_id)
    if cfg is None:
        raise HTTPException(404, f"Project '{project_id}' not found")
    return data_loader.list_configs(project_id)
