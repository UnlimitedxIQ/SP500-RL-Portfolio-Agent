from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import WebSocket

from .data_loader import get_runs_dir


_connections: dict[str, set[WebSocket]] = {}


async def register_ws(project_id: str, run_id: str, ws: WebSocket) -> None:
    key = f"{project_id}:{run_id}"
    if key not in _connections:
        _connections[key] = set()
    _connections[key].add(ws)


async def unregister_ws(project_id: str, run_id: str, ws: WebSocket) -> None:
    key = f"{project_id}:{run_id}"
    conns = _connections.get(key)
    if conns:
        conns.discard(ws)
        if not conns:
            del _connections[key]


async def broadcast(project_id: str, run_id: str, data: dict[str, Any]) -> None:
    key = f"{project_id}:{run_id}"
    conns = _connections.get(key)
    if not conns:
        return
    msg = json.dumps(data)
    dead: list[WebSocket] = []
    for ws in conns:
        try:
            await ws.send_text(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        conns.discard(ws)


async def poll_progress(project_id: str, run_id: str) -> None:
    runs_dir = get_runs_dir(project_id)
    if runs_dir is None:
        return

    progress_path = runs_dir / run_id / "live_progress.json"
    last_mtime = 0.0

    while True:
        key = f"{project_id}:{run_id}"
        if key not in _connections or not _connections[key]:
            break

        try:
            if progress_path.exists():
                mtime = progress_path.stat().st_mtime
                if mtime > last_mtime:
                    last_mtime = mtime
                    data = json.loads(progress_path.read_text(encoding="utf-8"))
                    await broadcast(project_id, run_id, data)

                    if data.get("state") in ("completed", "failed"):
                        break
        except Exception:
            pass

        await asyncio.sleep(2.0)
