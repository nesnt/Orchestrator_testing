from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from be_orchestrator.agents.llm import (
    extract_text_content,
    get_chat_model,
    get_structured_chat_model,
)
from be_orchestrator.agents.specialists import (
    describe_agent_tone,
    format_business_problems_text,
    resolve_business_tz,
    run_akuntan_agent,
    run_analis_agent,
    run_balas_chat_agent,
    run_copywriter_agent,
    run_gudang_agent,
    run_kasir_agent,
    run_penjadwal_agent,
    run_promo_agent,
)
from be_orchestrator.db.supabase_client import BusinessRepository
from be_orchestrator.orchestrator.state import OrchestratorState
from be_orchestrator.schemas import AgentStepResult, Event3D, ExecutionPlan, OrchestrateResponse
from be_orchestrator.ws.event_bus import event_bus

SPECIALIST_NODES = (
    "kasir_agent",
    "akuntan_agent",
    "gudang_agent",
    "penjadwal_agent",
    "analis_agent",
    "promo_agent",
    "copywriter_agent",
    "balas_chat_agent",
)


def _get_repo(config: RunnableConfig) -> BusinessRepository:
    configurable = config.get("configurable") or {}
    repo = configurable.get("repo")
    if repo is None:
        raise RuntimeError("BusinessRepository tidak ditemukan pada RunnableConfig.")
    return repo


def _compute_work_hours_note(preferences: dict[str, Any], timezone_name: str | None) -> str:
    work_start = str(preferences.get("work_start") or "")[:5]
    work_end = str(preferences.get("work_end") or "")[:5]
    if not work_start or not work_end:
        return ""
    now_hhmm = datetime.now(resolve_business_tz(timezone_name)).strftime("%H:%M")
    if work_start <= work_end:
        in_hours = work_start <= now_hhmm <= work_end
    else:
        in_hours = now_hhmm >= work_start or now_hhmm <= work_end

    if in_hours:
        return f"Saat ini dalam jam kerja operasional ({work_start}–{work_end})."
    return (
        f"Saat ini di luar jam kerja operasional ({work_start}–{work_end}, sekarang {now_hhmm}). "
        "Berikan balasan sopan dan infokan tindak lanjut pada jam operasional bila relevan."
    )


def _build_shared_context(step_results: list[dict[str, Any]]) -> str:
    if not step_results:
        return "(Ini adalah langkah pertama)"
    chunks = []
    for r in step_results:
        chunks.append(
            f"[Langkah {r['step_number']} - {r['agent_name']} ({r['agent_code']}) | Status: {r['status']}]:\n"
            f"Ringkasan: {r['summary']}\nData: {str(r.get('data', {}))[:1800]}"
        )
    return "\n\n".join(chunks)


# ============================================================================
# NODE 1: MANAGER / PLANNER (Pintu Masuk Utama)
# ============================================================================
async def manager_planner_node(
    state: OrchestratorState, config: RunnableConfig
) -> dict[str, Any]:
    repo = _get_repo(config)
    active_agents = state["active_agents"]
    has_image = bool(state.get("receipt_image_b64"))

    if not active_agents:
        return {
            "goal_summary": "Tidak ada agent aktif",
            "direct_reply": (
                "Saat ini belum ada AI Agent yang diaktifkan untuk bisnis ini. "
                "Silakan aktifkan minimal satu agent di katalog terlebih dahulu."
            ),
            "plan_steps": [],
            "current_step_idx": 0,
        }

    catalog_desc = "\n".join(
        f"- `{code}` ({meta['name']} | Ruangan 3D: {meta['room_node']}): {meta['description']}"
        for code, meta in active_agents.items()
    )

    tone = state["preferences"].get("tone", "friendly")
    planner_llm = get_structured_chat_model(ExecutionPlan, temperature=0.1)
    system_prompt = (
        "Kamu adalah **Manager Orchestrator** untuk ekosistem kerja AI Agent UMKM.\n"
        f"GAYA BAHASA AKTIF ({tone}): {describe_agent_tone(tone)}. "
        "Jika menulis `direct_reply_if_no_agent`, WAJIB ikuti gaya bahasa aktif ini secara ketat "
        "meskipun riwayat percakapan sebelumnya memakai gaya berbeda.\n"
        "Tugasmu adalah memecah perintah pemilik bisnis menjadi urutan kerja (0 s/d 5 langkah) "
        "dan mendelegasikannya HANYA kepada agent yang sedang AKTIF di bawah ini:\n\n"
        f"{catalog_desc}\n\n"
        "Aturan pendelegasian & kolaborasi berantai:\n"
        "0. OBROLAN RINGAN / SAPAAN / CURHAT UMUM: Jika user hanya menyapa, bertanya kemampuan asisten, "
        "atau mengajak ngobrol/curhat umum yang BELUM meminta cek data, pencatatan, atau analisis angka "
        "(misal: 'halo', 'aku mau curhat tentang bisnis bisa tidak?', 'kamu bisa apa saja?'), "
        "KOSONGKAN `steps=[]` dan tulis jawaban yang natural sesuai GAYA BAHASA AKTIF langsung di `direct_reply_if_no_agent` "
        "tanpa memanggil agent spesialis maupun menyimpan laporan apa pun.\n"
        "1. SELALU baca `Riwayat Percakapan Sesi Ini` terlebih dahulu! Jika pesan user adalah lanjutan/jawaban "
        "dari pertanyaan agen sebelumnya (misalnya user menyebut nama produk setelah ditanya agen Gudang, "
        "atau melengkapi harga/nominal setelah diminta agen Kasir/Gudang), teruskan ke agen yang relevan "
        "(seperti `gudang_agent` atau `kasir_agent`), JANGAN salah menganggapnya sebagai chat pelanggan (`balas_chat_agent`).\n"
        "2. Jika user ingin menambah menu/produk/barang baru, menambah/mengurangi/mengubah jumlah stok, "
        "mengubah harga jual/modal/batas minimum stok, menghapus produk/menu, ATAU mengecek stok gudang -> "
        "WAJIB tugaskan `gudang_agent` (meskipun detail harga/jumlah/satuan belum lengkap, JANGAN jawab langsung di "
        "`direct_reply_if_no_agent` agar `gudang_agent` memunculkan formulir klarifikasi).\n"
        "3. Jika ada foto nota/struk atau pencatatan transaksi penjualan (income) maupun belanja/pengeluaran kas (expense) -> tugaskan `kasir_agent`. "
        "Jika user membeli stok baru sekaligus ingin memasukkan/menambahkannya ke inventaris stok, atau mencatat penjualan sekaligus cek stok tipis, rangkai `kasir_agent` -> `gudang_agent`.\n"
        "4. Jika menanyakan rekap uang/laba/arus kas harian atau mingguan -> tugaskan `akuntan_agent`.\n"
        "5. Jika menanyakan kenapa omzet turun, produk laris, atau minta evaluasi/analisis data penjualan -> mulai dari `analis_agent`.\n"
        "6. Jika meminta ide diskon/bundling yang aman secara margin -> tugaskan `promo_agent`. "
        "Jika sekaligus minta materi konten/caption/poster, rangkai `promo_agent` -> `copywriter_agent`.\n"
        "7. Jika pesan jelas-jelas merupakan pertanyaan pelanggan eksternal yang ingin dibalas -> tugaskan `balas_chat_agent`.\n"
        "8. Jika user meminta mengatur jadwal booking pelanggan, antrean pesanan, pengingat tugas rutin, jam operasional/kerja, atau mengatur jadwal pengiriman laporan harian -> tugaskan `penjadwal_agent`.\n"
        "9. JANGAN menugaskan agent yang tidak ada di daftar aktif! Maksimal 5 langkah yang benar-benar relevan.\n"
        "10. Jika `Riwayat Percakapan Sesi Ini` sudah ada, JANGAN menyapa ulang dari awal pada `direct_reply_if_no_agent`."
    )
    history_block = state.get("chat_history") or "(Belum ada riwayat percakapan sebelumnya)"
    problems_txt = format_business_problems_text(state.get("business_problems"))
    problems_line = f"\nFokus Prioritas Masalah Usaha:\n{problems_txt}" if problems_txt else ""
    biz = state.get("business_info") or {}
    biz_details = [f"Usaha: {biz.get('name') or 'UMKM'}"]
    if biz.get("city"):
        biz_details.append(f"Kota/Lokasi: {biz['city']}")
    if biz.get("address"):
        biz_details.append(f"Alamat: {biz['address']}")
    if biz.get("phone"):
        biz_details.append(f"Telepon: {biz['phone']}")
    if biz.get("timezone"):
        biz_details.append(f"Zona Waktu: {biz['timezone']}")
    if biz.get("description"):
        biz_details.append(f"Deskripsi Usaha: {biz['description']}")
    biz_block = "\n".join(biz_details)
    user_prompt = (
        f"{biz_block}{problems_line}\n"
        f"Lampiran Foto Nota: {'ADA (wajib libatkan kasir_agent bila aktif)' if has_image else 'TIDAK ADA'}\n\n"
        f"Riwayat Percakapan Sesi Ini:\n{history_block}\n\n"
        f"Pesan Terbaru User: {state['user_message']}"
    )

    plan: ExecutionPlan = await planner_llm.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    # Filter hanya agent yang benar-benar aktif agar 100% aman dari halusinasi
    valid_steps: list[dict[str, Any]] = []
    for idx, st in enumerate(plan.steps, start=1):
        if st.agent_code in active_agents:
            valid_steps.append(
                {
                    "step_number": len(valid_steps) + 1,
                    "agent_code": st.agent_code,
                    "task_title": st.task_title,
                    "instruction": st.instruction,
                    "reason": st.reason,
                }
            )

    await event_bus.emit(
        Event3D(
            run_id=state["run_id"],
            business_id=state["business_id"],
            type="run.started",
            state="thinking",
            message=f"Manager menyusun rencana: {plan.goal_summary} ({len(valid_steps)} langkah)",
            payload={
                "goal_summary": plan.goal_summary,
                "steps": valid_steps,
            },
        ),
        repo=None,
    )

    return {
        "goal_summary": plan.goal_summary,
        "direct_reply": plan.direct_reply_if_no_agent,
        "plan_steps": valid_steps,
        "current_step_idx": 0,
    }


# ============================================================================
# ROUTER CONDITIONAL EDGE
# ============================================================================
def route_next_step(state: OrchestratorState) -> str:
    steps = state.get("plan_steps") or []
    idx = state.get("current_step_idx", 0)
    if idx < len(steps):
        next_code = steps[idx]["agent_code"]
        if next_code in SPECIALIST_NODES:
            return next_code
    return "synthesizer"


# ============================================================================
# FACTORY UNTUK SPECIALIST AGENT NODES + HANDOFF 3D
# ============================================================================
async def _emit_handoff_if_needed(
    state: OrchestratorState, current_step: dict[str, Any], repo: BusinessRepository
) -> None:
    idx = state["current_step_idx"]
    target_code = current_step["agent_code"]
    target_meta = state["active_agents"][target_code]

    if idx == 0:
        await event_bus.emit(
            Event3D(
                run_id=state["run_id"],
                business_id=state["business_id"],
                type="agent.handoff",
                agent_code="manager",
                target_agent_code=target_code,
                target_room_node=target_meta["room_node"],
                state="walking_to",
                message=f"Manager mendelegasikan tugas ke {target_meta['name']}: {current_step['task_title']}",
                payload={"step": current_step},
            ),
            repo=None,
        )
    else:
        prev_res = state["step_results"][-1]
        await event_bus.emit(
            Event3D(
                run_id=state["run_id"],
                business_id=state["business_id"],
                type="agent.handoff",
                agent_code=prev_res["agent_code"],
                agent_id=state["active_agents"][prev_res["agent_code"]]["id"],
                room_node=prev_res["room_node"],
                target_agent_code=target_code,
                target_room_node=target_meta["room_node"],
                state="walking_to",
                message=(
                    f"{prev_res['agent_name']} mengoper hasil kerja ke "
                    f"{target_meta['name']} ({target_meta['room_node']})"
                ),
                payload={"from_step": prev_res["step_number"], "to_step": current_step["step_number"]},
            ),
            repo=repo,
        )


def _make_specialist_node(agent_code: str):
    async def _node(state: OrchestratorState, config: RunnableConfig) -> dict[str, Any]:
        repo = _get_repo(config)
        idx = state["current_step_idx"]
        step_info = state["plan_steps"][idx]
        agent_meta = state["active_agents"][agent_code]
        shared_ctx = _build_shared_context(state["step_results"])
        if state.get("chat_history"):
            shared_ctx = (
                f"Riwayat Percakapan Sebelumnya:\n{state['chat_history']}\n\n"
                f"Hasil Langkah Sebelumnya:\n{shared_ctx}"
            )
        prefs = state["preferences"]
        autonomy_mode = prefs.get("autonomy_mode", "ask_first")
        tone = prefs.get("tone", "friendly")
        biz_name = state["business_info"].get("name", "UMKM")

        await _emit_handoff_if_needed(state, step_info, repo)

        if agent_code == "kasir_agent":
            res = await run_kasir_agent(
                run_id=state["run_id"],
                business_id=state["business_id"],
                agent_meta=agent_meta,
                instruction=step_info["instruction"],
                user_message=state["user_message"],
                shared_context=shared_ctx,
                autonomy_mode=autonomy_mode,
                origin_message_id=state.get("origin_message_id"),
                receipt_image_b64=state.get("receipt_image_b64"),
                receipt_mime_type=state.get("receipt_mime_type", "image/jpeg"),
                repo=repo,
            )
        elif agent_code == "akuntan_agent":
            res = await run_akuntan_agent(
                run_id=state["run_id"],
                business_id=state["business_id"],
                agent_meta=agent_meta,
                instruction=step_info["instruction"],
                user_message=state["user_message"],
                shared_context=shared_ctx,
                tone=tone,
                origin_message_id=state.get("origin_message_id"),
                repo=repo,
            )
        elif agent_code == "gudang_agent":
            res = await run_gudang_agent(
                run_id=state["run_id"],
                business_id=state["business_id"],
                business_name=biz_name,
                agent_meta=agent_meta,
                instruction=step_info["instruction"],
                user_message=state["user_message"],
                shared_context=shared_ctx,
                autonomy_mode=autonomy_mode,
                origin_message_id=state.get("origin_message_id"),
                repo=repo,
            )
        elif agent_code == "penjadwal_agent":
            res = await run_penjadwal_agent(
                run_id=state["run_id"],
                business_id=state["business_id"],
                business_info=state["business_info"],
                preferences=prefs,
                agent_meta=agent_meta,
                instruction=step_info["instruction"],
                user_message=state["user_message"],
                shared_context=shared_ctx,
                autonomy_mode=autonomy_mode,
                tone=tone,
                origin_message_id=state.get("origin_message_id"),
                repo=repo,
            )
        elif agent_code == "analis_agent":
            res = await run_analis_agent(
                run_id=state["run_id"],
                business_id=state["business_id"],
                business_name=biz_name,
                agent_meta=agent_meta,
                instruction=step_info["instruction"],
                user_message=state["user_message"],
                shared_context=shared_ctx,
                tone=tone,
                origin_message_id=state.get("origin_message_id"),
                repo=repo,
                business_problems=state.get("business_problems"),
            )
        elif agent_code == "promo_agent":
            res = await run_promo_agent(
                run_id=state["run_id"],
                business_id=state["business_id"],
                business_name=biz_name,
                agent_meta=agent_meta,
                instruction=step_info["instruction"],
                user_message=state["user_message"],
                shared_context=shared_ctx,
                origin_message_id=state.get("origin_message_id"),
                repo=repo,
            )
        elif agent_code == "copywriter_agent":
            res = await run_copywriter_agent(
                run_id=state["run_id"],
                business_id=state["business_id"],
                business_name=biz_name,
                agent_meta=agent_meta,
                instruction=step_info["instruction"],
                user_message=state["user_message"],
                shared_context=shared_ctx,
                tone=tone,
                origin_message_id=state.get("origin_message_id"),
                repo=repo,
            )
        else:
            res = await run_balas_chat_agent(
                run_id=state["run_id"],
                business_id=state["business_id"],
                business_info=state["business_info"],
                agent_meta=agent_meta,
                instruction=step_info["instruction"],
                user_message=state["user_message"],
                shared_context=shared_ctx,
                tone=tone,
                origin_message_id=state.get("origin_message_id"),
                repo=repo,
                work_hours_note=state.get("work_hours_note", ""),
            )

        step_record = {
            "step_number": step_info["step_number"],
            "agent_code": agent_code,
            "agent_name": agent_meta["name"],
            "room_node": agent_meta["room_node"],
            "task_id": res.get("task_id"),
            "status": res["status"],
            "requires_approval": res.get("requires_approval", False),
            "summary": res["summary"],
            "data": res.get("data", {}),
        }

        new_results = [*state["step_results"], step_record]
        new_approvals = list(state["pending_approvals"])
        if step_record["requires_approval"]:
            new_approvals.append(
                {
                    "task_id": step_record["task_id"],
                    "agent_code": agent_code,
                    "agent_name": agent_meta["name"],
                    "summary": step_record["summary"],
                    "draft": step_record["data"],
                }
            )

        # Kembalikan agent sebelumnya (jika selesai dan tidak menunggu approval) ke idle
        if not step_record["requires_approval"]:
            await asyncio.to_thread(
                repo.update_agent_live_status,
                state["business_id"],
                agent_meta["id"],
                "idle",
                "Siap menerima tugas",
                None,
            )

        return {
            "step_results": new_results,
            "pending_approvals": new_approvals,
            "current_step_idx": idx + 1,
        }

    return _node


# ============================================================================
# NODE AKHIR: SYNTHESIZER (Rangkuman Manager ke User)
# ============================================================================
async def synthesizer_node(
    state: OrchestratorState, config: RunnableConfig
) -> dict[str, Any]:
    repo = _get_repo(config)
    results = state.get("step_results") or []
    tone = state["preferences"].get("tone", "friendly")

    if not results:
        reply = (state.get("direct_reply") or "").strip() or (
            "Halo! Saya Manager AI bisnis Anda. Silakan berikan instruksi seperti catat transaksi, "
            "cek stok gudang, buat laporan keuangan, analisis penjualan, atau buat materi promosi."
        )
    else:
        shared_ctx = _build_shared_context(results)
        history_block = state.get("chat_history") or "(Percakapan baru)"
        work_note = state.get("work_hours_note", "")
        problems_txt = format_business_problems_text(state.get("business_problems"))
        extra_context = ""
        if problems_txt:
            extra_context += f"\n\nPrioritas Masalah UMKM:\n{problems_txt}"
        if work_note:
            extra_context += f"\n{work_note}"

        llm = get_chat_model(temperature=0.25)
        resp = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        f"Kamu adalah Bima, Manager AI untuk usaha '{state['business_info'].get('name')}' "
                        f"dengan gaya bahasa {describe_agent_tone(tone)}. "
                        "Rangkum hasil kerja tim agent di bawah ini secara AKURAT sesuai fakta `Status` dan `Ringkasan` tiap langkah:\n"
                        "- Jika Status langkah adalah `completed`, sampaikan bahwa perubahan/pencatatan SUDAH berhasil disimpan ke sistem.\n"
                        "- Jika Status langkah adalah `awaiting_approval`, JANGAN mengklaim data sudah tersimpan; jelaskan bahwa draf sudah siap dan menunggu pemilik menekan tombol Setujui.\n"
                        "- Jika Status langkah adalah `needs_clarification`, JANGAN mengklaim data tersimpan atau menyiapkan draf; sampaikan data yang kurang atau tidak valid sesuai `Ringkasan` dan minta user melengkapinya terlebih dahulu.\n"
                        "- JANGAN mengarang angka atau mengklaim produk/transaksi berhasil ditambah jika tidak tercantum di `execution_result` / `Ringkasan`.\n"
                        "- ATURAN PENULISAN NATURAL: DILARANG keras menulis nama kode internal (seperti `analis_agent`, `gudang_agent`, `kasir_agent`, `penjadwal_agent`), "
                        "nama fungsi/aksi (seperti `create_product`, `update_product`, `delete_product`), status kode (`completed`, `awaiting_approval`, `needs_clarification`), "
                        "atau path file (`/assets/...`) di dalam balasan. Gunakan bahasa Indonesia yang natural sesuai gaya bahasa yang diminta.\n"
                        f"- GAYA BAHASA AKTIF ({tone}): Wajib patuhi gaya bahasa '{describe_agent_tone(tone)}' secara konsisten meskipun `Riwayat Percakapan Sebelumnya` memakai gaya lain.\n"
                        "- FORMAT RUPIAH: Selalu format nominal uang dengan pemisah ribuan titik ala Indonesia, contoh `Rp 102.000` atau `Rp 6.727.000` (bukan koma).\n"
                        "- KONTINUITAS CHAT: Jika `Riwayat Percakapan Sebelumnya` sudah ada, JANGAN menyapa ulang dari awal (seperti 'Halo Kak! Senang banget menyapa lagi...'). Langsung lanjutkan jawaban secara natural sesuai konteks."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Riwayat Percakapan Sebelumnya:\n{history_block}{extra_context}\n\n"
                        f"Pesan Terbaru User: {state['user_message']}\n\n"
                        f"Hasil Kerja Tim Agent:\n{shared_ctx}"
                    )
                ),
            ]
        )
        reply = extract_text_content(resp.content)
        if not reply:
            fallback_lines = [
                f"- {r.get('agent_name') or r.get('agent_code', 'Agen')}: {r.get('summary')}"
                for r in results
                if r.get("summary")
            ]
            reply = (
                "\n".join(fallback_lines)
                if fallback_lines
                else "Perintah selesai diproses, namun sistem tidak menerima ringkasan teks dari AI. Silakan cek detail langkah atau kirim ulang instruksi Anda."
            )

    # Simpan balasan terpadu ke chat_messages
    last_agent_id = None
    if results:
        last_code = results[-1]["agent_code"]
        last_agent_id = state["active_agents"][last_code]["id"]

    await asyncio.to_thread(
        repo.add_chat_message,
        state["session_id"],
        "assistant",
        reply,
        last_agent_id,
    )

    await event_bus.emit(
        Event3D(
            run_id=state["run_id"],
            business_id=state["business_id"],
            type="run.completed",
            state="idle",
            message="Seluruh rangkaian tugas selesai dikoordinasikan oleh Manager.",
            payload={
                "steps_executed": len(results),
                "pending_approvals_count": len(state.get("pending_approvals") or []),
            },
        ),
        repo=None,
    )

    return {"final_reply": reply}


def build_orchestrator_graph():
    builder = StateGraph(OrchestratorState)
    builder.add_node("manager_planner", manager_planner_node)
    builder.add_node("synthesizer", synthesizer_node)

    routing_map: dict[str, str] = {"synthesizer": "synthesizer"}
    for code in SPECIALIST_NODES:
        builder.add_node(code, _make_specialist_node(code))
        routing_map[code] = code

    builder.add_edge(START, "manager_planner")
    builder.add_conditional_edges("manager_planner", route_next_step, routing_map)

    for code in SPECIALIST_NODES:
        builder.add_conditional_edges(code, route_next_step, routing_map)

    builder.add_edge("synthesizer", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# Singleton compiled LangGraph
orchestrator_graph = build_orchestrator_graph()


async def run_orchestration(
    *,
    business_id: str,
    message: str,
    repo: BusinessRepository,
    session_id: str | None = None,
    channel: str = "web",
    receipt_image_b64: str | None = None,
    receipt_mime_type: str = "image/jpeg",
) -> OrchestrateResponse:
    run_id = f"run_{uuid4().hex[:12]}"
    ctx = await asyncio.to_thread(repo.get_business_context, business_id)

    ensured_session_id = await asyncio.to_thread(
        repo.ensure_chat_session, business_id, session_id, channel, message[:60]
    )
    prev_msgs = (
        await asyncio.to_thread(repo.get_recent_chat_messages, ensured_session_id, 10)
        if hasattr(repo, "get_recent_chat_messages")
        else []
    )
    chat_history_str = "\n".join(
        f"{'User' if m.get('role') == 'user' else 'Bima'}: {str(m.get('content') or '')[:600]}"
        for m in prev_msgs
        if m.get("content")
    )
    user_msg_row = await asyncio.to_thread(
        repo.add_chat_message, ensured_session_id, "user", message, None
    )

    active_map = {a["code"]: a for a in ctx["active_agents"]}
    preferences = ctx.get("preferences") or {}
    biz_problems = ctx.get("problems") or []
    work_hours_note = _compute_work_hours_note(
        preferences, ctx["business"].get("timezone")
    )

    initial_state: OrchestratorState = {
        "run_id": run_id,
        "business_id": business_id,
        "session_id": ensured_session_id,
        "business_info": ctx["business"],
        "preferences": preferences,
        "business_problems": biz_problems,
        "work_hours_note": work_hours_note,
        "active_agents": active_map,
        "user_message": message,
        "chat_history": chat_history_str,
        "origin_message_id": user_msg_row.get("id"),
        "receipt_image_b64": receipt_image_b64,
        "receipt_mime_type": receipt_mime_type,
        "goal_summary": "",
        "direct_reply": None,
        "plan_steps": [],
        "current_step_idx": 0,
        "step_results": [],
        "pending_approvals": [],
        "final_reply": "",
    }

    try:
        final_state = await orchestrator_graph.ainvoke(
            initial_state,
            config={
                "configurable": {
                    "thread_id": ensured_session_id,
                    "repo": repo,
                }
            },
        )
    except Exception as exc:
        raw_err = str(exc).lower()
        friendly_ws_msg = (
            "Maaf, asisten AI membutuhkan waktu terlalu lama untuk merespons. Silakan coba lagi."
            if any(k in raw_err for k in ("timeout", "timed out", "deadline"))
            else "Maaf, pemrosesan pesan terhenti karena kendala sementara. Silakan kirim ulang pesan Anda."
        )
        await event_bus.emit(
            Event3D(
                run_id=run_id,
                business_id=business_id,
                type="run.failed",
                state="error",
                message=friendly_ws_msg,
            )
        )
        raise

    return OrchestrateResponse(
        run_id=run_id,
        business_id=business_id,
        session_id=ensured_session_id,
        goal_summary=final_state.get("goal_summary", ""),
        final_reply=final_state.get("final_reply", ""),
        steps=[AgentStepResult(**s) for s in final_state.get("step_results", [])],
        pending_approvals=final_state.get("pending_approvals", []),
    )
