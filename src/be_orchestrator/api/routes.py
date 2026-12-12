from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse

from be_orchestrator.agents.llm import LLMConfigError
from be_orchestrator.agents.specialists import resolve_task_approval
from be_orchestrator.api.deps import get_repo, get_service_repo
from be_orchestrator.config import get_settings
from be_orchestrator.db.supabase_client import BusinessRepository
from be_orchestrator.integrations.whatsapp import (
    IncomingWaMessage,
    download_media_as_base64,
    format_reply_for_whatsapp,
    normalize_phone_number,
    parse_incoming_webhook,
    send_wa_image,
    send_wa_text,
)
from be_orchestrator.orchestrator.graph import run_orchestration
from be_orchestrator.schemas import (
    Event3D,
    OrchestrateRequest,
    OrchestrateResponse,
    ReportScheduleRequest,
    TaskDecisionRequest,
    ToggleAgentRequest,
    UpdatePreferencesRequest,
    UpdateProblemsRequest,
    WhatsAppConnectRequest,
    WhatsAppTestRequest,
)
from be_orchestrator.services.daily_report import generate_and_archive_daily_report
from be_orchestrator.ws.event_bus import event_bus

router = APIRouter(prefix="/api/v1", tags=["Orchestrator & Agents"])
ASSETS_DIR = Path("generated_assets")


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
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc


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
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        updated = await asyncio.to_thread(
            repo.toggle_business_agent, resolved_id, agent_code, body.is_active
        )
        await event_bus.emit(
            Event3D(
                run_id="catalog",
                business_id=resolved_id,
                type="agent.state_changed",
                agent_code=agent_code,
                agent_id=updated["id"],
                room_node=updated["room_node"],
                state="idle" if body.is_active else "done",
                message=f"{updated['name']} {'diaktifkan' if body.is_active else 'dinonaktifkan'}.",
                payload={"is_active": body.is_active},
            )
        )
        return updated
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc


@router.get(
    "/businesses/{business_id}/settings",
    summary="Ambil seluruh konfigurasi Setting UMKM (F-39, F-40, F-41, F-43)",
)
async def get_business_settings(
    business_id: str,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        return await asyncio.to_thread(repo.get_settings_bundle, resolved_id)
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc


@router.patch(
    "/businesses/{business_id}/preferences",
    summary="Ubah mode otonomi, gaya bahasa, dan jam kerja agent",
)
async def update_preferences(
    business_id: str,
    body: UpdatePreferencesRequest,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
    updated = await asyncio.to_thread(
        repo.update_preferences,
        resolved_id,
        body.autonomy_mode,
        body.tone,
        body.work_start,
        body.work_end,
    )
    return {"business_id": resolved_id, "preferences": updated}


@router.put(
    "/businesses/{business_id}/report-schedule",
    summary="Atur jadwal laporan harian usaha",
)
async def upsert_report_schedule(
    business_id: str,
    body: ReportScheduleRequest,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
    schedule = await asyncio.to_thread(
        repo.upsert_report_schedule,
        resolved_id,
        body.is_active,
        body.send_time,
    )
    return {"business_id": resolved_id, "report_schedule": schedule}


@router.post(
    "/businesses/{business_id}/reports/daily/run",
    summary="Jalankan ringkasan laporan harian secara langsung dan simpan ke Arsip (F-41)",
)
async def run_daily_report_now(
    business_id: str,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        return await generate_and_archive_daily_report(resolved_id, repo)
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc


@router.put(
    "/businesses/{business_id}/problems",
    summary="Perbarui daftar prioritas masalah utama UMKM pasca-onboarding (F-43)",
)
async def update_problems(
    business_id: str,
    body: UpdateProblemsRequest,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        problems = await asyncio.to_thread(
            repo.update_business_problems, resolved_id, body.problems, body.other_note
        )
        return {"business_id": resolved_id, "problems": problems}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ============================================================================
# ARCHIVES ENDPOINTS (F-30, F-31, F-32)
# ============================================================================
@router.get(
    "/businesses/{business_id}/archives",
    summary="Daftar arsip konten/laporan hasil generate AI dengan filter tipe & tanggal",
)
async def list_archives(
    business_id: str,
    content_type: Literal["all", "image", "caption", "document", "report"] = Query(
        default="all"
    ),
    date_from: str | None = Query(default=None, description="ISO datetime mulai (UTC)"),
    date_to: str | None = Query(default=None, description="ISO datetime selesai (UTC)"),
    specific_date: str | None = Query(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Filter tanggal YYYY-MM-DD"
    ),
    search: str | None = Query(default=None, description="Kata kunci judul, isi, atau nama agen"),
    sort: Literal["newest", "oldest", "title_asc"] = Query(default="newest"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        data = await asyncio.to_thread(
            repo.list_generated_content,
            resolved_id,
            content_type,
            date_from,
            date_to,
            specific_date,
            search,
            sort,
            limit,
            offset,
        )
        return {"business_id": resolved_id, **data}
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc


@router.get(
    "/businesses/{business_id}/archives/{content_id}",
    summary="Ambil detail satu item arsip hasil generate AI",
)
async def get_archive_item(
    business_id: str,
    content_id: str,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        return await asyncio.to_thread(repo.get_generated_content_item, resolved_id, content_id)
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc


@router.get(
    "/businesses/{business_id}/archives/{content_id}/download",
    summary="Unduh berkas arsip (SVG/PNG poster, Markdown dokumen/laporan, atau TXT caption)",
)
async def download_archive_item(
    business_id: str,
    content_id: str,
    repo: BusinessRepository = Depends(get_repo),
):
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        item = await asyncio.to_thread(repo.get_generated_content_item, resolved_id, content_id)
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc

    raw_title = (item.get("title") or item.get("type") or "arsip-ai").strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", raw_title).strip("-")[:48] or "arsip-ai"
    content_type = item.get("type")
    body = (item.get("body") or "").strip()

    if content_type == "image" and body.startswith("http"):
        import httpx

        try:
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                resp = await client.get(body)
            if resp.status_code == 200:
                ct = resp.headers.get("content-type", "image/png").split(";")[0].strip()
                ext = ".jpg" if "jpeg" in ct else ".png"
                return Response(
                    content=resp.content,
                    media_type=ct,
                    headers={"Content-Disposition": f'attachment; filename="{slug}{ext}"'},
                )
        except Exception:
            pass
        raise HTTPException(status_code=404, detail="Berkas gambar poster tidak dapat diunduh dari storage.")

    if content_type == "image" and body.startswith("/assets/"):
        rel_name = body[len("/assets/") :].split("?")[0].strip()
        if rel_name and "/" not in rel_name and "\\" not in rel_name:
            target_path = (ASSETS_DIR / rel_name).resolve()
            if target_path.parent == ASSETS_DIR.resolve() and target_path.is_file():
                ext = target_path.suffix or ".svg"
                media_map = {
                    ".svg": "image/svg+xml",
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                }
                return FileResponse(
                    path=str(target_path),
                    filename=f"{slug}{ext}",
                    media_type=media_map.get(ext.lower(), "application/octet-stream"),
                )
        raise HTTPException(status_code=404, detail="Berkas gambar poster tidak ditemukan di server.")

    def _strip_inline_md(text_line: str) -> str:
        text_line = re.sub(r"\*\*([\s\S]+?)\*\*", r"\1", text_line)
        text_line = re.sub(r"\*([^*\n]+)\*", r"\1", text_line)
        return re.sub(r"`([^`]+)`", r"\1", text_line)

    cleaned_lines: list[str] = []
    for raw_line in body.splitlines():
        trimmed = raw_line.strip()
        if not trimmed or trimmed == ">":
            cleaned_lines.append("")
            continue
        if trimmed.startswith("# "):
            heading = _strip_inline_md(trimmed[2:]).upper()
            cleaned_lines.append(heading)
            cleaned_lines.append("=" * min(48, max(8, len(heading))))
        elif re.match(r"^#{2,6}\s+", trimmed):
            heading = _strip_inline_md(re.sub(r"^#{2,6}\s+", "", trimmed))
            cleaned_lines.append(f"\n{heading}")
            cleaned_lines.append("-" * min(40, max(6, len(heading))))
        elif trimmed in ("---", "***"):
            cleaned_lines.append("-" * 40)
        elif trimmed.startswith("> "):
            cleaned_lines.append(f"  {_strip_inline_md(trimmed[2:])}")
        elif trimmed.startswith("- ") or trimmed.startswith("* "):
            cleaned_lines.append(f"• {_strip_inline_md(trimmed[2:])}")
        else:
            cleaned_lines.append(_strip_inline_md(raw_line))

    plain_body = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()
    return Response(
        content=f"{plain_body}\n",
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{slug}.txt"'},
    )


@router.delete(
    "/businesses/{business_id}/archives/{content_id}",
    summary="Hapus item arsip & bersihkan aset lokal poster bila ada",
)
async def delete_archive_item(
    business_id: str,
    content_id: str,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        return await asyncio.to_thread(
            repo.delete_generated_content, resolved_id, content_id, ASSETS_DIR
        )
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc


def _friendly_ai_http_error(exc: Exception) -> HTTPException:
    """Ubah error teknis orkestrasi menjadi pesan HTTP yang aman dan mudah dipahami pengguna."""
    raw = str(exc).lower()
    if any(k in raw for k in ("timeout", "timed out", "deadline")):
        return HTTPException(
            status_code=504,
            detail="Maaf, asisten AI membutuhkan waktu terlalu lama untuk merespons. Silakan coba kirim ulang pesan Anda.",
        )
    if any(k in raw for k in ("429", "quota", "resource_exhausted", "rate limit")):
        return HTTPException(
            status_code=503,
            detail="Asisten AI sedang sibuk melayani banyak permintaan. Mohon tunggu sebentar lalu coba lagi.",
        )
    return HTTPException(
        status_code=500,
        detail="Maaf, terjadi kendala sementara saat memproses perintah Anda. Silakan coba lagi.",
    )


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
        raise HTTPException(
            status_code=503,
            detail="Layanan asisten AI sedang tidak tersedia sementara. Silakan coba lagi beberapa saat.",
        ) from exc
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc
    except Exception as exc:
        raise _friendly_ai_http_error(exc) from exc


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
        raise HTTPException(
            status_code=503,
            detail="Layanan asisten AI sedang tidak tersedia sementara. Silakan coba lagi beberapa saat.",
        ) from exc
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc
    except Exception as exc:
        raise _friendly_ai_http_error(exc) from exc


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


# ============================================================================
# CENTRALIZED WHATSAPP BOT ADMIN ROUTES & WEBHOOK
# ============================================================================
@router.get(
    "/businesses/{business_id}/whatsapp",
    summary="Ambil status koneksi WhatsApp bisnis",
)
async def get_whatsapp_status(
    business_id: str,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
    except ValueError as exc:
        msg = str(exc)
        status_code = 400 if "dinonaktifkan" in msg.lower() else 404
        raise HTTPException(status_code=status_code, detail=msg) from exc
    conn = await asyncio.to_thread(repo.get_whatsapp_connection, resolved_id)
    settings = get_settings()
    return {
        "business_id": resolved_id,
        "connection": conn,
        "bot_number": settings.wa_bot_number or None,
        "provider": settings.wa_provider,
        "wa_configured": bool((settings.wa_api_token or "").strip()),
    }


@router.post(
    "/businesses/{business_id}/whatsapp/connect",
    summary="Tautkan nomor WA pemilik & kirim sapaan pertama dari Bot Admin",
)
async def connect_whatsapp_bot(
    business_id: str,
    body: WhatsAppConnectRequest,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    try:
        resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        normalized_phone = normalize_phone_number(body.phone_number)
        ctx = await asyncio.to_thread(repo.get_business_context, resolved_id)
        biz_name = ctx["business"].get("name") or "UMKM Anda"
        settings = get_settings()
        provider = body.provider or settings.wa_provider or "fonnte"

        await asyncio.to_thread(
            repo.upsert_whatsapp_connection,
            resolved_id,
            normalized_phone,
            provider,
            "pending",
        )

        greeting = (
            f"Halo pemilik *{biz_name}*! Saya *Bima*, Manager AI dari Nova.\n\n"
            "Nomor WhatsApp Anda sekarang sudah terhubung sebagai akses alternatif Command Center. "
            "Anda bisa langsung membalas chat ini untuk:\n"
            "• Mencatat transaksi atau kirim foto nota\n"
            "• Mengecek atau mengubah stok barang\n"
            "• Meminta laporan & ide promo\n"
            "• Membalas *SETUJU* / *TOLAK* untuk persetujuan tugas"
        )
        delivery = await send_wa_text(normalized_phone, greeting)

        wa_configured = bool((settings.wa_api_token or "").strip())
        if delivery.get("sent"):
            final_status = "connected"
        elif delivery.get("simulated"):
            final_status = "pending"
        else:
            final_status = "error"
        conn = await asyncio.to_thread(
            repo.upsert_whatsapp_connection,
            resolved_id,
            normalized_phone,
            provider,
            final_status,
        )
        return {
            "business_id": resolved_id,
            "connection": conn,
            "delivery": delivery,
            "wa_configured": wa_configured,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/businesses/{business_id}/whatsapp/test",
    summary="Kirim pesan tes dari Bot Admin ke nomor WA terdaftar",
)
async def test_whatsapp_bot(
    business_id: str,
    body: WhatsAppTestRequest | None = None,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
    conn = await asyncio.to_thread(repo.get_whatsapp_connection, resolved_id)
    if not conn or conn.get("status") == "disconnected":
        raise HTTPException(
            status_code=404,
            detail="Belum ada nomor WhatsApp yang terhubung untuk bisnis ini.",
        )
    test_msg = (
        (body.message if body and body.message else None)
        or "Tes koneksi berhasil! Bot Admin Nova siap menerima perintah Anda dari WhatsApp."
    )
    delivery = await send_wa_text(conn["phone_number"], test_msg)
    return {"business_id": resolved_id, "phone_number": conn["phone_number"], "delivery": delivery}


@router.delete(
    "/businesses/{business_id}/whatsapp/disconnect",
    summary="Putuskan koneksi Bot WhatsApp untuk bisnis ini",
)
async def disconnect_whatsapp_bot(
    business_id: str,
    repo: BusinessRepository = Depends(get_repo),
) -> dict[str, Any]:
    resolved_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
    result = await asyncio.to_thread(repo.disconnect_whatsapp, resolved_id)
    return {"business_id": resolved_id, "connection": result}


async def process_incoming_whatsapp_message(
    incoming: IncomingWaMessage,
    repo: BusinessRepository,
) -> None:
    """Background handler for incoming WA messages from the platform gateway."""
    try:
        sender_phone = normalize_phone_number(incoming.sender_phone)
    except ValueError:
        return

    match = await asyncio.to_thread(repo.get_business_by_wa_phone, sender_phone)
    if not match:
        await send_wa_text(
            sender_phone,
            "Maaf, layanan WhatsApp ini khusus untuk pemilik bisnis yang terdaftar. "
            "Jika Anda pemilik bisnis, silakan hubungkan nomor Anda di menu *Settings → Bot WhatsApp* pada dashboard web.",
        )
        return

    business_id = match["business_id"]
    text = (incoming.text or "").strip()

    # Fast-path HITL approval via WhatsApp reply (explicit keywords only, fresh < 24h)
    tokens = text.split(maxsplit=1)
    first_word = tokens[0].upper() if tokens else ""
    extra_note = tokens[1].strip() if len(tokens) > 1 else ""
    approve_words = {"SETUJU", "APPROVE"}
    reject_words = {"TOLAK", "BATAL", "REJECT"}

    if (text.upper() in approve_words) or (first_word in reject_words):
        pending_tasks = await asyncio.to_thread(
            repo.list_business_tasks, business_id, "awaiting_approval", 5
        )
        fresh_task: dict[str, Any] | None = None
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        for pt in pending_tasks:
            raw_ts = pt.get("created_at")
            if not raw_ts:
                fresh_task = pt
                break
            try:
                parsed_ts = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
                if parsed_ts >= cutoff:
                    fresh_task = pt
                    break
            except ValueError:
                fresh_task = pt
                break

        if fresh_task:
            decision = "approve" if text.upper() in approve_words else "reject"
            note_str = (
                f"{extra_note} (via WhatsApp {sender_phone})"
                if extra_note
                else f"Dikonfirmasi via WhatsApp ({sender_phone})"
            )
            resolved = await resolve_task_approval(
                task_id=fresh_task["id"],
                decision=decision,
                note=note_str,
                repo=repo,
            )
            summary_txt = format_reply_for_whatsapp(
                str(resolved.get("result_summary") or f"Tugas berhasil di-{decision}.")
            )
            await send_wa_text(sender_phone, summary_txt)
            return

    if not text and not incoming.media_url:
        return

    img_b64: str | None = None
    mime_type = incoming.mime_type or "image/jpeg"
    if incoming.media_url:
        try:
            img_b64, mime_type = await download_media_as_base64(incoming.media_url)
        except Exception:
            img_b64 = None

    effective_message = text or "Tolong catat transaksi dari foto nota ini."
    session_id = await asyncio.to_thread(repo.get_or_create_whatsapp_session, business_id)

    try:
        orch_res = await run_orchestration(
            business_id=business_id,
            message=effective_message,
            repo=repo,
            session_id=session_id,
            channel="whatsapp",
            receipt_image_b64=img_b64,
            receipt_mime_type=mime_type,
        )
    except Exception as exc:
        await send_wa_text(
            sender_phone,
            f"Maaf, terjadi kendala saat memproses perintah Anda: {exc}",
        )
        return

    reply_text = format_reply_for_whatsapp(orch_res.final_reply)
    if orch_res.pending_approvals:
        reply_text += "\n\nBalas *SETUJU* untuk menjalankan atau *TOLAK* untuk membatalkan."

    await send_wa_text(sender_phone, reply_text)

    # Send generated raster poster image if any step produced one
    settings = get_settings()
    pub_base = (settings.backend_public_url or f"http://localhost:{settings.port}").rstrip("/")
    assets_dir = Path("generated_assets")
    for st in orch_res.steps:
        poster = (st.data or {}).get("poster")
        if isinstance(poster, dict):
            wa_rel = poster.get("wa_url") or poster.get("url")
            wa_fname = poster.get("wa_file_name") or poster.get("file_name")
            if wa_rel and not str(wa_rel).lower().endswith(".svg"):
                local_file = (assets_dir / str(wa_fname)) if wa_fname else None
                full_url = f"{pub_base}{wa_rel}"
                await send_wa_image(
                    sender_phone,
                    full_url,
                    caption="Desain poster promosi Anda",
                    file_path=local_file,
                )


@router.get(
    "/webhooks/whatsapp",
    summary="Endpoint verifikasi webhook Meta Cloud API (hub.challenge)",
)
async def whatsapp_webhook_verify(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> PlainTextResponse:
    settings = get_settings()
    expected = (settings.wa_webhook_secret or "").strip()
    if hub_mode == "subscribe" and hub_challenge is not None:
        if not expected or hub_verify_token == expected:
            return PlainTextResponse(content=hub_challenge)
    raise HTTPException(status_code=403, detail="Webhook verification failed.")


@router.post(
    "/webhooks/whatsapp",
    summary="Webhook terpusat penerima pesan WhatsApp dari gateway platform",
)
async def whatsapp_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_webhook_secret: str | None = Header(default=None),
    secret: str | None = Query(default=None),
    repo: BusinessRepository = Depends(get_service_repo),
) -> dict[str, Any]:
    settings = get_settings()
    expected_secret = (settings.wa_webhook_secret or "").strip()
    if expected_secret:
        provided = (x_webhook_secret or secret or "").strip()
        if provided != expected_secret:
            raise HTTPException(status_code=401, detail="Invalid WhatsApp webhook secret.")

    payload = await request.json()
    incoming = parse_incoming_webhook(settings.wa_provider, payload)
    if incoming.is_from_me or incoming.is_group or not incoming.sender_phone:
        return {"status": "ignored"}

    background_tasks.add_task(process_incoming_whatsapp_message, incoming, repo)
    return {"status": "accepted"}
