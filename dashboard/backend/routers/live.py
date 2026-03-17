from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..services import progress_watcher

router = APIRouter(tags=["live"])

HEARTBEAT_INTERVAL = 30  # seconds


@router.websocket("/api/ws/live/{project_id}/{run_id}")
async def ws_live(websocket: WebSocket, project_id: str, run_id: str):
    await websocket.accept()
    await progress_watcher.register_ws(project_id, run_id, websocket)

    poll_task = asyncio.create_task(
        progress_watcher.poll_progress(project_id, run_id)
    )

    async def heartbeat():
        try:
            while True:
                await asyncio.sleep(HEARTBEAT_INTERVAL)
                await websocket.send_text(json.dumps({"type": "ping"}))
        except Exception:
            pass

    hb_task = asyncio.create_task(heartbeat())

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        poll_task.cancel()
        hb_task.cancel()
        await progress_watcher.unregister_ws(project_id, run_id, websocket)
