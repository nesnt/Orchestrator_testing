from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from typing import Any

from fastapi import WebSocket

from be_orchestrator.db.supabase_client import BusinessRepository
from be_orchestrator.schemas import DbAgentState, Event3D, Visual3DState


def _map_visual_to_db_state(visual: Visual3DState | None) -> DbAgentState:
    if visual in ("listening", "thinking", "walking_to", "working", "talking"):
        return "working"
    if visual == "waiting_approval":
        return "waiting_approval"
    return "idle"


class EventBus3D:
    """
    Mengelola koneksi WebSocket ke project 3D sekaligus menyinkronkan
    state ke tabel `public.agent_live_status` (Supabase Realtime).
    """

    def __init__(self, max_history: int = 100):
        # business_id -> set[WebSocket]; "*" untuk global listener/debugger
        self._connections: dict[str, set[WebSocket]] = defaultdict(set)
        self._history: dict[str, deque[dict[str, Any]]] = defaultdict(
            lambda: deque(maxlen=max_history)
        )
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket, business_id: str = "*") -> None:
        await websocket.accept()
        async with self._lock:
            self._connections[business_id].add(websocket)

        ready_evt = Event3D(
            run_id="system",
            business_id=business_id,
            type="connection.ready",
            message=f"Terhubung ke 3D Event Stream (scope={business_id})",
            payload={"recent_events_count": len(self._history.get(business_id, []))},
        )
        await websocket.send_json(ready_evt.model_dump())

    async def disconnect(self, websocket: WebSocket, business_id: str = "*") -> None:
        async with self._lock:
            self._connections[business_id].discard(websocket)

    def get_recent_events(self, business_id: str) -> list[dict[str, Any]]:
        return list(self._history.get(business_id, []))

    async def emit(
        self,
        event: Event3D,
        repo: BusinessRepository | None = None,
        current_task_id: str | None = None,
    ) -> None:
        data = event.model_dump()
        self._history[event.business_id].append(data)
        self._history["*"].append(data)

        # Sinkronkan ke Supabase Realtime (public.agent_live_status) jika ada agent_id & state
        if repo is not None and event.agent_id is not None and event.state is not None:
            db_state = _map_visual_to_db_state(event.state)
            status_txt = event.message[:160] if event.message else None
            await asyncio.to_thread(
                repo.update_agent_live_status,
                event.business_id,
                event.agent_id,
                db_state,
                status_txt,
                current_task_id,
            )

        # Broadcast ke semua listener di business_id tersebut + global listener "*"
        targets = set(self._connections.get(event.business_id, set())) | set(
            self._connections.get("*", set())
        )
        dead: list[tuple[str, WebSocket]] = []
        for ws in targets:
            try:
                await ws.send_json(data)
            except Exception:
                for key in (event.business_id, "*"):
                    if ws in self._connections.get(key, set()):
                        dead.append((key, ws))

        if dead:
            async with self._lock:
                for key, ws in dead:
                    self._connections[key].discard(ws)


# Singleton global event bus
event_bus = EventBus3D()
