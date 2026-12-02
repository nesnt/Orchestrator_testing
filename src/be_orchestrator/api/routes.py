from __future__ import annotations

import asyncio
import base64
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile

from be_orchestrator.agents.llm import LLMConfigError
from be_orchestrator.agents.specialists import resolve_task_approval
from be_orchestrator.api.deps import get_repo
from be_orchestrator.db.supabase_client import BusinessRepository
from be_orchestrator.orchestrator.graph import run_orchestration
from be_orchestrator.schemas import (
    Event3D,
    OrchestrateRequest,
    OrchestrateResponse,
    TaskDecisionRequest,
    ToggleAgentRequest,
    UpdatePreferencesRequest,
)
from be_orchestrator.ws.event_bus import event_bus

router = APIRouter(prefix="/api/v1", tags=["Orchestrator & Agents"])


@router.get("/businesses", summary="Daftar bisnis UMKM yang tersedia")
async def list_businesses(repo: BusinessRepository = Depends(get_repo)) -> dict[str, Any]:
    rows = await asyncio.to_thread(repo.list_businesses)
    return {"count": len(rows), "businesses": rows}


@router.get(
    "/businesses/{business_id}/context",
    summary="Ambil profil bisnis, preferensi, katalog 7 agent, dan live status 3D",
)
async def get_business_context(
    business_id: str, repo: BusinessRepository = Depends(get_repo)
) -> dict[str, Any]:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        return await asyncio.to_thread(repo.get_business_context, resolved_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch(
    "/businesses/{business_id}/agents/{agent_code}",
    summary="Aktifkan / nonaktifkan template agent pada katalog bisnis",
)
async def toggle_agent(
    business_id: str,
    agent_code: str,
    body: ToggleAgentRequest,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        updated = await asyncio.to_thread(
            repo.toggle_business_agent, business_id, agent_code, body.is_active
        )
        await event_bus.emit(
            Event3D(
                run_id="catalog",
                business_id=business_id,
                type="agent.state_changed",
                agent_code=agent_code,
                agent_id=updated["id"],
                room_node=updated["room_node"],
                state="idle" if body.is_active else "done",
                message=f"{updated['name']} {'diaktifkan' if body.is_active else 'dinonaktifkan'}.",
            )
        )
        return updated
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch(
    "/businesses/{business_id}/preferences",
    summary="Ubah mode otonomi (ask_first / allow_all) & gaya bahasa (tone)",
)
async def update_preferences(
    business_id: str,
    body: UpdatePreferencesRequest,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    updated = await asyncio.to_thread(
        repo.update_preferences, business_id, body.autonomy_mode, body.tone
    )
    return {"business_id": business_id, "preferences": updated}


@router.post(
    "/orchestrate",
    response_model=OrchestrateResponse,
    summary="Pintu masuk utama Manager Orchestrator (JSON + opsional base64 foto nota)",
)
async def orchestrate_json(
    req: OrchestrateRequest,
    repo: BusinessRepository = Depends(get_repo),
) -> OrchestrateResponse:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, req.business_id)
        return await run_orchestration(
            business_id=resolved_id,
            message=req.message,
            repo=repo,
            session_id=req.session_id,
            channel=req.channel,
            receipt_image_b64=req.receipt_image_base64,
            receipt_mime_type=req.receipt_mime_type,
        )
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/orchestrate/upload",
    response_model=OrchestrateResponse,
    summary="Pintu masuk Manager Orchestrator dengan upload file foto nota langsung (multipart)",
)
async def orchestrate_multipart(
    business_id: str = Form(...),
    message: str = Form(...),
    session_id: str | None = Form(default=None),
    channel: str = Form(default="web"),
    receipt_file: UploadFile | None = File(default=None),
    repo: BusinessRepository = Depends(get_repo),
) -> OrchestrateResponse:
    img_b64: str | None = None
    mime_type = "image/jpeg"
    if receipt_file is not None:
        raw_bytes = await receipt_file.read()
        if raw_bytes:
            img_b64 = base64.b64encode(raw_bytes).decode("ascii")
            mime_type = receipt_file.content_type or "image/jpeg"

    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        return await run_orchestration(
            business_id=resolved_id,
            message=message,
            repo=repo,
            session_id=session_id,
            channel=channel,
            receipt_image_b64=img_b64,
            receipt_mime_type=mime_type,
        )
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/businesses/{business_id}/tasks",
    summary="Daftar antrean tugas & approval (Human-in-the-Loop)",
)
async def list_tasks(
    business_id: str,
    status: str | None = Query(
        default=None,
        description="Filter status, misal: awaiting_approval, in_progress, completed",
    ),
    limit: int = Query(default=30, ge=1, le=100),
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
    rows = await asyncio.to_thread(repo.list_business_tasks, resolved_id, status, limit)
    return {"count": len(rows), "tasks": rows}


@router.post(
    "/tasks/{task_id}/decide",
    summary="Setujui (approve) atau tolak (reject) aksi agent yang menunggu persetujuan",
)
async def decide_task(
    task_id: str,
    body: TaskDecisionRequest,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        updated = await resolve_task_approval(
            task_id=task_id,
            decision=body.decision,
            note=body.note,
            repo=repo,
        )
        return {"status": "ok", "decision": body.decision, "task": updated}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/events/{business_id}/recent",
    summary="Riwayat event 3D terakhir di memori server",
)
async def get_recent_3d_events(business_id: str) -> dict[str, Any]:
    events = event_bus.get_recent_events(business_id)
    return {"count": len(events), "events": events}


@router.post(
    "/businesses/{business_id}/demo/reset-status",
    summary="Reset seluruh status 3D agent menjadi idle (persiapan ulang demo juri)",
)
async def reset_demo_status(
    business_id: str,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
    count = await asyncio.to_thread(repo.reset_all_agents_idle, resolved_id)
    await event_bus.emit(
        Event3D(
            run_id="demo_reset",
            business_id=resolved_id,
            type="run.completed",
            state="idle",
            message=f"Seluruh {count} agent direset ke status idle.",
        )
    )
    return {"business_id": resolved_id, "reset_agents": count}


@router.post(
    "/businesses/{business_id}/demo/simulate-3d",
    summary="Simulasi koreografi 3D tanpa kuota LLM (untuk tes koneksi visual 3D & Realtime)",
)
async def simulate_3d_choreography(
    business_id: str,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    ctx = await asyncio.to_thread(repo.get_business_context, business_id)
    active = {a["code"]: a for a in ctx["active_agents"]}
    run_id = f"sim_{uuid4().hex[:8]}"

    sequence = [
        ("kasir_agent", "working", "Mencatat nota penjualan Rp220.000..."),
        ("gudang_agent", "working", "Mengecek sisa stok biji kopi & gula aren..."),
        ("promo_agent", "working", "Menghitung margin paket bundling sore..."),
        ("copywriter_agent", "talking", "Menyiapkan caption & poster promo..."),
    ]

    emitted = 0
    prev_code: str | None = None
    for code, v_state, msg in sequence:
        if code not in active:
            continue
        meta = active[code]
        if prev_code and prev_code in active:
            await event_bus.emit(
                Event3D(
                    run_id=run_id,
                    business_id=business_id,
                    type="agent.handoff",
                    agent_code=prev_code,
                    room_node=active[prev_code]["room_node"],
                    target_agent_code=code,
                    target_room_node=meta["room_node"],
                    state="walking_to",
                    message=f"Oper konteks dari {active[prev_code]['name']} ke {meta['name']}",
                )
            )
        await event_bus.emit(
            Event3D(
                run_id=run_id,
                business_id=business_id,
                type="agent.state_changed",
                agent_code=code,
                agent_id=meta["id"],
                room_node=meta["room_node"],
                state=v_state,  # type: ignore[arg-type]
                message=msg,
            ),
            repo=repo,
        )
        emitted += 1
        await asyncio.sleep(0.6)
        await asyncio.to_thread(
            repo.update_agent_live_status, business_id, meta["id"], "idle", "Siap menerima tugas", None
        )
        prev_code = code

    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="run.completed",
            state="idle",
            message="Simulasi koreografi 3D selesai.",
        )
    )
    return {"run_id": run_id, "steps_simulated": emitted}
