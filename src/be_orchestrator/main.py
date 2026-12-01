from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from be_orchestrator.api.routes import router as api_router
from be_orchestrator.config import get_settings
from be_orchestrator.ws.event_bus import event_bus

ASSETS_DIR = Path("generated_assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="UMKM 3D AI Agent Orchestrator (be_orchestrator)",
        description=(
            "Backend Orchestrator berbasis LangGraph + FastAPI + Supabase Realtime + WebSocket "
            "untuk mengatur ekosistem 7 AI Agent UMKM dan menyinkronkannya ke dunia 3D."
        ),
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
    app.include_router(api_router)

    @app.get("/health", tags=["System"])
    async def health_check() -> dict[str, object]:
        s = get_settings()
        has_service_key = bool(s.effective_supabase_secret_key)
        has_gemini_key = bool(
            s.gemini_api_key and s.gemini_api_key != "your_gemini_api_key_here"
        )
        return {
            "status": "ok",
            "supabase_url": s.supabase_url,
            "supabase_service_key_configured": has_service_key,
            "gemini_api_key_configured": has_gemini_key,
            "gemini_model": s.effective_gemini_model,
            "catalog_agents_count": 7,
        }

    @app.websocket("/ws/3d-events")
    async def ws_global_3d_events(websocket: WebSocket) -> None:
        await event_bus.connect(websocket, business_id="*")
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            await event_bus.disconnect(websocket, business_id="*")

    @app.websocket("/ws/3d-events/{business_id}")
    async def ws_business_3d_events(websocket: WebSocket, business_id: str) -> None:
        await event_bus.connect(websocket, business_id=business_id)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            await event_bus.disconnect(websocket, business_id=business_id)

    return app


app = create_app()
