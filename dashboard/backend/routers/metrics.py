from __future__ import annotations

from fastapi import APIRouter

from ..services import run_manager

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/gpu")
async def get_gpu():
    return run_manager.get_gpu_info()
