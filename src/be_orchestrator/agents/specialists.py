from __future__ import annotations

import asyncio
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from be_orchestrator.agents.llm import (
    extract_receipt_multimodal,
    extract_text_content,
    generate_poster_asset,
    get_chat_model,
    get_structured_chat_model,
)
from be_orchestrator.db.supabase_client import BusinessRepository
from be_orchestrator.schemas import (
    CopywriterOutput,
    Event3D,
    GudangOutput,
    PromoOutput,
)
from be_orchestrator.ws.event_bus import event_bus

ASSETS_DIR = Path("generated_assets")


def _format_products_for_prompt(products: list[dict[str, Any]]) -> str:
    if not products:
        return "(Belum ada produk terdaftar)"
    lines = []
    for p in products:
        price = float(p.get("price") or 0)
        cost = float(p.get("cost_price") or 0)
        stock = p.get("stock_qty")
        min_s = p.get("min_stock")
        low_flag = " [STOK MENIPIS!]" if p.get("is_low_stock") else ""
        lines.append(
            f"- {p['name']} (SKU: {p.get('sku') or '-'}, Satuan: {p.get('unit') or 'pcs'}): "
            f"Jual Rp{price:,.0f} | Modal Rp{cost:,.0f} | Stok: {stock} (Min: {min_s}){low_flag}"
        )
    return "\n".join(lines)


def _format_transactions_summary(transactions: list[dict[str, Any]]) -> dict[str, Any]:
    today = date.today()
    seven_days_ago = (today - timedelta(days=7)).isoformat()
    fourteen_days_ago = (today - timedelta(days=14)).isoformat()
    today_iso = today.isoformat()

    income_today = 0.0
    expense_today = 0.0
    income_7d = 0.0
    expense_7d = 0.0
    income_prev_7d = 0.0
    by_category: dict[str, float] = {}

    for t in transactions:
        amt = float(t.get("amount") or 0)
        t_type = t.get("type")
        t_date = str(t.get("transaction_date") or "")
        cat_obj = t.get("transaction_categories") or {}
        cat_name = cat_obj.get("name") if isinstance(cat_obj, dict) else "Lainnya"
        cat_key = f"{t_type}:{cat_name or 'Lainnya'}"
        by_category[cat_key] = by_category.get(cat_key, 0.0) + amt

        if t_date == today_iso:
            if t_type == "income":
                income_today += amt
            else:
                expense_today += amt
        if t_date >= seven_days_ago:
            if t_type == "income":
                income_7d += amt
            else:
                expense_7d += amt
        elif fourteen_days_ago <= t_date < seven_days_ago:
            if t_type == "income":
                income_prev_7d += amt

    lines = []
    for t in transactions[:20]:
        cat_obj = t.get("transaction_categories") or {}
        cat_name = cat_obj.get("name") if isinstance(cat_obj, dict) else "-"
        lines.append(
            f"- [{t.get('transaction_date')}] {str(t.get('type')).upper()} ({cat_name}): "
            f"Rp{float(t.get('amount') or 0):,.0f} — {t.get('description') or '-'}"
        )

    return {
        "income_today": income_today,
        "expense_today": expense_today,
        "net_today": income_today - expense_today,
        "income_7d": income_7d,
        "expense_7d": expense_7d,
        "net_7d": income_7d - expense_7d,
        "income_prev_7d": income_prev_7d,
        "by_category": by_category,
        "recent_lines": "\n".join(lines) if lines else "(Belum ada transaksi)",
    }


# ============================================================================
# 1. AGEN KASIR (Keuangan - Room_Finance)
# ============================================================================
async def run_kasir_agent(
    *,
    run_id: str,
    business_id: str,
    agent_meta: dict[str, Any],
    instruction: str,
    user_message: str,
    shared_context: str,
    autonomy_mode: str,
    origin_message_id: int | None,
    receipt_image_b64: str | None,
    receipt_mime_type: str,
    repo: BusinessRepository,
) -> dict[str, Any]:
    agent_id = agent_meta["id"]
    room_node = agent_meta["room_node"]
    products = await asyncio.to_thread(repo.get_products, business_id)
    products_txt = _format_products_for_prompt(products)
    categories_txt = "Income: Penjualan, Pendapatan Lain | Expense: Bahan Baku, Operasional, Gaji, Sewa"

    task = await asyncio.to_thread(
        repo.create_agent_task,
        business_id,
        agent_id,
        "create_transaction",
        "Mencatat transaksi kasir",
        {"instruction": instruction},
        "in_progress",
        autonomy_mode == "ask_first",
        origin_message_id,
    )
    task_id = task["id"]

    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="kasir_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="working",
            message="Mengekstrak rincian nominal & item transaksi...",
            payload={"task_id": task_id},
        ),
        repo=repo,
        current_task_id=task_id,
    )

    extraction = await asyncio.to_thread(
        extract_receipt_multimodal,
        f"Instruksi Manager: {instruction}\nPesan User: {user_message}\nKonteks Sebelumnya: {shared_context}",
        products_txt,
        categories_txt,
        receipt_image_b64,
        receipt_mime_type,
    )
    payload_data = extraction.model_dump()

    if autonomy_mode == "ask_first":
        summary = (
            f"Draf transaksi {extraction.transaction_type.upper()} sebesar "
            f"Rp{extraction.total_amount:,.0f} ({extraction.description}) siap dicatat — menunggu persetujuan pemilik."
        )
        await asyncio.to_thread(
            repo.update_agent_task,
            task_id,
            "awaiting_approval",
            summary,
            None,
            payload_data,
        )
        await event_bus.emit(
            Event3D(
                run_id=run_id,
                business_id=business_id,
                type="approval.required",
                agent_code="kasir_agent",
                agent_id=agent_id,
                room_node=room_node,
                state="waiting_approval",
                message=summary,
                payload={"task_id": task_id, "action": "create_transaction", "draft": payload_data},
            ),
            repo=repo,
            current_task_id=task_id,
        )
        return {
            "task_id": task_id,
            "status": "awaiting_approval",
            "requires_approval": True,
            "summary": summary,
            "data": payload_data,
        }

    # Mode allow_all: langsung simpan ke public.transactions (+ trigger stok)
    recorded = await asyncio.to_thread(
        repo.record_transaction,
        business_id,
        extraction.transaction_type,
        extraction.total_amount,
        extraction.description,
        extraction.category_name,
        extraction.transaction_date,
        task_id,
        [i.model_dump() for i in extraction.items],
    )
    summary = (
        f"Transaksi {extraction.transaction_type.upper()} Rp{extraction.total_amount:,.0f} "
        f"('{extraction.description}') berhasil dicatat ke buku kas."
    )
    await asyncio.to_thread(
        repo.update_agent_task,
        task_id,
        "completed",
        summary,
        None,
        {**payload_data, "recorded_transaction_id": recorded["transaction"]["id"]},
    )
    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="kasir_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="done",
            message=summary,
            payload={"task_id": task_id, "transaction_id": recorded["transaction"]["id"]},
        ),
        repo=repo,
    )
    return {
        "task_id": task_id,
        "status": "completed",
        "requires_approval": False,
        "summary": summary,
        "data": {**payload_data, "recorded": recorded},
    }


# ============================================================================
# 2. AGEN AKUNTAN (Keuangan - Room_Finance)
# ============================================================================
async def run_akuntan_agent(
    *,
    run_id: str,
    business_id: str,
    agent_meta: dict[str, Any],
    instruction: str,
    user_message: str,
    shared_context: str,
    tone: str,
    origin_message_id: int | None,
    repo: BusinessRepository,
) -> dict[str, Any]:
    agent_id = agent_meta["id"]
    room_node = agent_meta["room_node"]
    task = await asyncio.to_thread(
        repo.create_agent_task,
        business_id,
        agent_id,
        "send_report",
        "Menyusun laporan keuangan & arus kas",
        {"instruction": instruction},
        "in_progress",
        False,
        origin_message_id,
    )
    task_id = task["id"]

    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="akuntan_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="working",
            message="Menghitung pemasukan, pengeluaran, dan laba bersih...",
            payload={"task_id": task_id},
        ),
        repo=repo,
        current_task_id=task_id,
    )

    txns = await asyncio.to_thread(repo.get_recent_transactions, business_id, 30)
    stats = _format_transactions_summary(txns)

    llm = get_chat_model(temperature=0.2)
    resp = await llm.ainvoke(
        [
            SystemMessage(
                content=(
                    f"Kamu adalah Agen Akuntan UMKM profesional dengan gaya bahasa '{tone}'. "
                    "Susun ringkasan laporan keuangan harian dan 7 hari terakhir secara akurat "
                    "berdasarkan angka nyata dari database berikut."
                )
            ),
            HumanMessage(
                content=(
                    f"Instruksi: {instruction}\nPertanyaan User: {user_message}\n"
                    f"Konteks Agent Lain: {shared_context}\n\n"
                    f"Rekap Hari Ini: Pemasukan Rp{stats['income_today']:,.0f}, "
                    f"Pengeluaran Rp{stats['expense_today']:,.0f}, Arus Kas Bersih Rp{stats['net_today']:,.0f}\n"
                    f"Rekap 7 Hari Terakhir: Pemasukan Rp{stats['income_7d']:,.0f}, "
                    f"Pengeluaran Rp{stats['expense_7d']:,.0f}, Arus Kas Bersih Rp{stats['net_7d']:,.0f}\n"
                    f"Rincian per Kategori (30 hari): {stats['by_category']}\n"
                    f"Daftar Transaksi Terbaru:\n{stats['recent_lines']}"
                )
            ),
        ]
    )
    report_body = extract_text_content(resp.content)
    saved_doc = await asyncio.to_thread(
        repo.save_generated_content,
        business_id,
        agent_id,
        task_id,
        "report",
        "Laporan Keuangan Akuntan",
        report_body,
    )
    summary = (
        f"Laporan keuangan selesai: Arus kas bersih 7 hari Rp{stats['net_7d']:,.0f} "
        f"(Pemasukan Rp{stats['income_7d']:,.0f} vs Pengeluaran Rp{stats['expense_7d']:,.0f})."
    )
    await asyncio.to_thread(repo.update_agent_task, task_id, "completed", summary)
    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="artifact.created",
            agent_code="akuntan_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="done",
            message=summary,
            payload={"task_id": task_id, "content_id": saved_doc["id"], "type": "report"},
        ),
        repo=repo,
    )
    return {
        "task_id": task_id,
        "status": "completed",
        "requires_approval": False,
        "summary": summary,
        "data": {"metrics": stats, "report": report_body, "content_id": saved_doc["id"]},
    }


# ============================================================================
# 3. AGEN GUDANG (Operasional - Room_Stock)
# ============================================================================
async def run_gudang_agent(
    *,
    run_id: str,
    business_id: str,
    business_name: str,
    agent_meta: dict[str, Any],
    instruction: str,
    user_message: str,
    shared_context: str,
    origin_message_id: int | None,
    repo: BusinessRepository,
) -> dict[str, Any]:
    agent_id = agent_meta["id"]
    room_node = agent_meta["room_node"]
    task = await asyncio.to_thread(
        repo.create_agent_task,
        business_id,
        agent_id,
        "update_stock",
        "Audit stok gudang & draf order supplier",
        {"instruction": instruction},
        "in_progress",
        False,
        origin_message_id,
    )
    task_id = task["id"]

    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="gudang_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="working",
            message="Memeriksa inventaris barang & ambang stok minimum...",
            payload={"task_id": task_id},
        ),
        repo=repo,
        current_task_id=task_id,
    )

    products = await asyncio.to_thread(repo.get_products, business_id)
    products_txt = _format_products_for_prompt(products)

    llm = get_structured_chat_model(GudangOutput, temperature=0.1)
    gudang_out: GudangOutput = await llm.ainvoke(
        [
            SystemMessage(
                content=(
                    f"Kamu adalah Agen Gudang untuk usaha '{business_name}'. "
                    "Periksa produk yang stoknya di bawah min_stock ([STOK MENIPIS!]) atau habis (0). "
                    "Buat draf pesan restock ke supplier yang sopan dan jelas beserta saran jumlah order."
                )
            ),
            HumanMessage(
                content=(
                    f"Instruksi: {instruction}\nPesan User: {user_message}\n"
                    f"Konteks Sebelumnya: {shared_context}\n\nData Stok Saat Ini:\n{products_txt}"
                )
            ),
        ]
    )
    out_dict = gudang_out.model_dump()

    # Jika ada kebutuhan restock ke supplier, minta approval pemilik sebelum order/update stok dieksekusi
    if gudang_out.needs_restock and gudang_out.restock_items:
        summary = (
            f"Ditemukan {len(gudang_out.restock_items)} produk menipis/habis. "
            "Draf PO ke supplier telah disiapkan dan menunggu persetujuan Anda."
        )
        await asyncio.to_thread(
            repo.update_agent_task,
            task_id,
            "awaiting_approval",
            summary,
            None,
            out_dict,
        )
        await event_bus.emit(
            Event3D(
                run_id=run_id,
                business_id=business_id,
                type="approval.required",
                agent_code="gudang_agent",
                agent_id=agent_id,
                room_node=room_node,
                state="waiting_approval",
                message=summary,
                payload={"task_id": task_id, "action": "update_stock", "draft": out_dict},
            ),
            repo=repo,
            current_task_id=task_id,
        )
        return {
            "task_id": task_id,
            "status": "awaiting_approval",
            "requires_approval": True,
            "summary": summary,
            "data": out_dict,
        }

    await asyncio.to_thread(repo.update_agent_task, task_id, "completed", gudang_out.summary, None, out_dict)
    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="gudang_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="done",
            message=gudang_out.summary,
            payload={"task_id": task_id},
        ),
        repo=repo,
    )
    return {
        "task_id": task_id,
        "status": "completed",
        "requires_approval": False,
        "summary": gudang_out.summary,
        "data": out_dict,
    }


# ============================================================================
# 4. AGEN ANALIS (Analisis - Room_HR)
# ============================================================================
async def run_analis_agent(
    *,
    run_id: str,
    business_id: str,
    business_name: str,
    agent_meta: dict[str, Any],
    instruction: str,
    user_message: str,
    shared_context: str,
    tone: str,
    origin_message_id: int | None,
    repo: BusinessRepository,
) -> dict[str, Any]:
    agent_id = agent_meta["id"]
    room_node = agent_meta["room_node"]
    task = await asyncio.to_thread(
        repo.create_agent_task,
        business_id,
        agent_id,
        "send_report",
        "Analisis performa penjualan & stok produk",
        {"instruction": instruction},
        "in_progress",
        False,
        origin_message_id,
    )
    task_id = task["id"]

    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="analis_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="working",
            message="Menganalisis tren omzet, margin produk, dan perputaran stok...",
            payload={"task_id": task_id},
        ),
        repo=repo,
        current_task_id=task_id,
    )

    products = await asyncio.to_thread(repo.get_products, business_id)
    txns = await asyncio.to_thread(repo.get_recent_transactions, business_id, 30)
    stats = _format_transactions_summary(txns)
    products_txt = _format_products_for_prompt(products)

    llm = get_chat_model(temperature=0.25)
    resp = await llm.ainvoke(
        [
            SystemMessage(
                content=(
                    f"Kamu adalah Agen Analis Bisnis UMKM '{business_name}' dengan gaya '{tone}'. "
                    "Analisis: (1) Perbandingan omzet 7 hari terakhir vs minggu sebelumnya, "
                    "(2) Produk bermargin tinggi atau stok berlebih yang potensial didorong promo, "
                    "(3) Risiko kehabisan stok yang menghambat penjualan, dan (4) 3 saran taktis konkret."
                )
            ),
            HumanMessage(
                content=(
                    f"Instruksi: {instruction}\nPertanyaan User: {user_message}\n"
                    f"Konteks Agent Lain: {shared_context}\n\n"
                    f"Omzet 7 Hari Terakhir: Rp{stats['income_7d']:,.0f} (Minggu sebelumnya: Rp{stats['income_prev_7d']:,.0f})\n"
                    f"Pengeluaran 7 Hari Terakhir: Rp{stats['expense_7d']:,.0f}\n"
                    f"Data Produk & Stok:\n{products_txt}\n\n"
                    f"Transaksi Terbaru:\n{stats['recent_lines']}"
                )
            ),
        ]
    )
    analysis_text = extract_text_content(resp.content)
    saved = await asyncio.to_thread(
        repo.save_generated_content,
        business_id,
        agent_id,
        task_id,
        "report",
        "Analisis Performa & Strategi Bisnis",
        analysis_text,
    )
    summary = "Analisis tren penjualan, stok potensial, dan rekomendasi strategi selesai disusun."
    await asyncio.to_thread(repo.update_agent_task, task_id, "completed", summary)
    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="artifact.created",
            agent_code="analis_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="done",
            message=summary,
            payload={"task_id": task_id, "content_id": saved["id"], "type": "report"},
        ),
        repo=repo,
    )
    return {
        "task_id": task_id,
        "status": "completed",
        "requires_approval": False,
        "summary": summary,
        "data": {"analysis": analysis_text, "content_id": saved["id"]},
    }


# ============================================================================
# 5. AGEN PROMO (Pemasaran - Room_Marketing)
# ============================================================================
async def run_promo_agent(
    *,
    run_id: str,
    business_id: str,
    business_name: str,
    agent_meta: dict[str, Any],
    instruction: str,
    user_message: str,
    shared_context: str,
    origin_message_id: int | None,
    repo: BusinessRepository,
) -> dict[str, Any]:
    agent_id = agent_meta["id"]
    room_node = agent_meta["room_node"]
    task = await asyncio.to_thread(
        repo.create_agent_task,
        business_id,
        agent_id,
        "generate_content",
        "Merancang skema diskon & kalkulasi margin aman",
        {"instruction": instruction},
        "in_progress",
        False,
        origin_message_id,
    )
    task_id = task["id"]

    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="promo_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="working",
            message="Menghitung simulasi diskon agar margin tetap untung...",
            payload={"task_id": task_id},
        ),
        repo=repo,
        current_task_id=task_id,
    )

    products = await asyncio.to_thread(repo.get_products, business_id)
    products_txt = _format_products_for_prompt(products)

    llm = get_structured_chat_model(PromoOutput, temperature=0.2)
    promo_out: PromoOutput = await llm.ainvoke(
        [
            SystemMessage(
                content=(
                    f"Kamu adalah Agen Promo & Pricing UMKM '{business_name}'. "
                    "Usulkan skema diskon pada produk yang stoknya memadai (hindari produk yang stoknya 0). "
                    "WAJIB pastikan promo_price > cost_price sehingga net_margin_per_unit selalu positif!"
                )
            ),
            HumanMessage(
                content=(
                    f"Instruksi: {instruction}\nPesan User: {user_message}\n"
                    f"Insight Sebelumnya: {shared_context}\n\nDaftar Produk & HPP:\n{products_txt}"
                )
            ),
        ]
    )
    out_dict = promo_out.model_dump()
    doc_lines = [f"# {promo_out.campaign_title}\n\n{promo_out.summary}\n"]
    for s in promo_out.suggestions:
        doc_lines.append(
            f"- **{s.product_name}**: Harga Normal Rp{s.normal_price:,.0f} → "
            f"Promo Rp{s.promo_price:,.0f} (Diskon {s.discount_percent:.0f}%) | "
            f"HPP Rp{s.cost_price:,.0f} | Margin Bersih Rp{s.net_margin_per_unit:,.0f}/unit ({s.net_margin_percent:.1f}%) — {s.rationale}"
        )

    saved = await asyncio.to_thread(
        repo.save_generated_content,
        business_id,
        agent_id,
        task_id,
        "document",
        promo_out.campaign_title,
        "\n".join(doc_lines),
    )
    await asyncio.to_thread(repo.update_agent_task, task_id, "completed", promo_out.summary, None, out_dict)
    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="artifact.created",
            agent_code="promo_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="done",
            message=promo_out.summary,
            payload={"task_id": task_id, "content_id": saved["id"], "promo": out_dict},
        ),
        repo=repo,
    )
    return {
        "task_id": task_id,
        "status": "completed",
        "requires_approval": False,
        "summary": promo_out.summary,
        "data": {**out_dict, "content_id": saved["id"]},
    }


# ============================================================================
# 6. AGEN COPYWRITER (Pemasaran - Room_Marketing)
# ============================================================================
async def run_copywriter_agent(
    *,
    run_id: str,
    business_id: str,
    business_name: str,
    agent_meta: dict[str, Any],
    instruction: str,
    user_message: str,
    shared_context: str,
    tone: str,
    origin_message_id: int | None,
    repo: BusinessRepository,
) -> dict[str, Any]:
    agent_id = agent_meta["id"]
    room_node = agent_meta["room_node"]
    task = await asyncio.to_thread(
        repo.create_agent_task,
        business_id,
        agent_id,
        "generate_content",
        "Membuat caption sosmed & desain poster promosi",
        {"instruction": instruction},
        "in_progress",
        False,
        origin_message_id,
    )
    task_id = task["id"]

    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="copywriter_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="working",
            message="Menulis copywriting promosi & merender desain poster...",
            payload={"task_id": task_id},
        ),
        repo=repo,
        current_task_id=task_id,
    )

    products = await asyncio.to_thread(repo.get_products, business_id)
    products_txt = _format_products_for_prompt(products)

    llm = get_structured_chat_model(CopywriterOutput, temperature=0.6)
    copy_out: CopywriterOutput = await llm.ainvoke(
        [
            SystemMessage(
                content=(
                    f"Kamu adalah Agen Copywriter kreatif untuk UMKM '{business_name}' dengan tone '{tone}'. "
                    "Buat caption Instagram menarik, pesan broadcast WhatsApp singkat, dan teks poster utama."
                )
            ),
            HumanMessage(
                content=(
                    f"Instruksi: {instruction}\nPesan User: {user_message}\n"
                    f"Materi dari Agent Lain (mis. Promo/Analis): {shared_context}\n\n"
                    f"Produk Toko:\n{products_txt}"
                )
            ),
        ]
    )

    poster_asset = await asyncio.to_thread(
        generate_poster_asset,
        copy_out.poster_visual_prompt,
        copy_out.poster_headline,
        copy_out.poster_subheadline,
        business_name,
        ASSETS_DIR,
    )

    caption_saved = await asyncio.to_thread(
        repo.save_generated_content,
        business_id,
        agent_id,
        task_id,
        "caption",
        copy_out.title,
        f"Instagram:\n{copy_out.instagram_caption}\n\nWhatsApp:\n{copy_out.whatsapp_broadcast}",
    )
    poster_saved = await asyncio.to_thread(
        repo.save_generated_content,
        business_id,
        agent_id,
        task_id,
        "image",
        f"Poster: {copy_out.poster_headline}",
        poster_asset["url"],
    )

    out_dict = {
        **copy_out.model_dump(),
        "poster": poster_asset,
        "caption_content_id": caption_saved["id"],
        "poster_content_id": poster_saved["id"],
    }
    summary = f"Caption promosi '{copy_out.title}' & desain poster ({poster_asset['url']}) siap digunakan."
    await asyncio.to_thread(repo.update_agent_task, task_id, "completed", summary, None, out_dict)
    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="artifact.created",
            agent_code="copywriter_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="done",
            message=summary,
            payload={"task_id": task_id, "poster_url": poster_asset["url"], "copy": out_dict},
        ),
        repo=repo,
    )
    return {
        "task_id": task_id,
        "status": "completed",
        "requires_approval": False,
        "summary": summary,
        "data": out_dict,
    }


# ============================================================================
# 7. AGEN BALAS CHAT (Pemasaran/Service - Room_Service)
# ============================================================================
async def run_balas_chat_agent(
    *,
    run_id: str,
    business_id: str,
    business_info: dict[str, Any],
    agent_meta: dict[str, Any],
    instruction: str,
    user_message: str,
    shared_context: str,
    tone: str,
    origin_message_id: int | None,
    repo: BusinessRepository,
) -> dict[str, Any]:
    agent_id = agent_meta["id"]
    room_node = agent_meta["room_node"]
    task = await asyncio.to_thread(
        repo.create_agent_task,
        business_id,
        agent_id,
        "other",
        "Menyusun balasan pertanyaan pelanggan",
        {"instruction": instruction},
        "in_progress",
        False,
        origin_message_id,
    )
    task_id = task["id"]

    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="balas_chat_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="talking",
            message="Mengecek katalog produk & stok untuk menjawab pelanggan...",
            payload={"task_id": task_id},
        ),
        repo=repo,
        current_task_id=task_id,
    )

    products = await asyncio.to_thread(repo.get_products, business_id)
    products_txt = _format_products_for_prompt(products)

    llm = get_chat_model(temperature=0.3)
    resp = await llm.ainvoke(
        [
            SystemMessage(
                content=(
                    f"Kamu adalah Agen Customer Service '{business_info.get('name')}' dengan gaya '{tone}'. "
                    "Jawab pertanyaan pelanggan secara ramah, jujur berdasarkan stok nyata (jika stok 0 katakan sedang habis "
                    "dan tawarkan alternatif yang tersedia). Jangan mengarang harga."
                )
            ),
            HumanMessage(
                content=(
                    f"Profil Toko: Alamat={business_info.get('address') or '-'}, Kota={business_info.get('city') or '-'}, "
                    f"Telp={business_info.get('phone') or '-'}\n"
                    f"Instruksi: {instruction}\nChat Masuk: {user_message}\n"
                    f"Konteks Tambahan: {shared_context}\n\nDaftar Produk & Ketersediaan:\n{products_txt}"
                )
            ),
        ]
    )
    reply_draft = extract_text_content(resp.content)
    summary = "Balasan chat pelanggan selesai disiapkan berdasarkan stok & harga terkini."
    await asyncio.to_thread(
        repo.update_agent_task,
        task_id,
        "completed",
        summary,
        None,
        {"customer_reply": reply_draft},
    )
    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="agent.state_changed",
            agent_code="balas_chat_agent",
            agent_id=agent_id,
            room_node=room_node,
            state="done",
            message=summary,
            payload={"task_id": task_id, "customer_reply": reply_draft},
        ),
        repo=repo,
    )
    return {
        "task_id": task_id,
        "status": "completed",
        "requires_approval": False,
        "summary": summary,
        "data": {"customer_reply": reply_draft},
    }


# ============================================================================
# HUMAN-IN-THE-LOOP (HITL) APPROVAL EXECUTOR
# ============================================================================
async def resolve_task_approval(
    *,
    task_id: str,
    decision: str,
    note: str | None,
    repo: BusinessRepository,
) -> dict[str, Any]:
    task = await asyncio.to_thread(repo.get_agent_task, task_id)
    if not task:
        raise ValueError(f"Task '{task_id}' tidak ditemukan.")
    if task["status"] != "awaiting_approval":
        raise ValueError(
            f"Task '{task_id}' berstatus '{task['status']}', bukan 'awaiting_approval'."
        )

    business_id = task["business_id"]
    agent_id = task["agent_id"]
    agent_info = task.get("agents") or {}
    agent_code = agent_info.get("code", "kasir_agent")
    room_node = agent_info.get("room_node", "Room_Finance")
    payload = task.get("payload") or {}
    action = task["action"]
    run_id = f"hitl_{task_id[:8]}"

    if decision == "reject":
        summary = f"Ditolak oleh pemilik bisnis{f': {note}' if note else '.'}"
        updated = await asyncio.to_thread(
            repo.update_agent_task, task_id, "rejected", summary, None, None, True
        )
        await event_bus.emit(
            Event3D(
                run_id=run_id,
                business_id=business_id,
                type="approval.resolved",
                agent_code=agent_code,
                agent_id=agent_id,
                room_node=room_node,
                state="idle",
                message=summary,
                payload={"task_id": task_id, "decision": "reject"},
            ),
            repo=repo,
        )
        return updated

    # Decision == approve -> eksekusi aksi nyata ke Supabase!
    exec_result: dict[str, Any] = {}
    if action == "create_transaction":
        recorded = await asyncio.to_thread(
            repo.record_transaction,
            business_id,
            payload.get("transaction_type", "income"),
            float(payload.get("total_amount", 0)),
            payload.get("description", "Transaksi disetujui"),
            payload.get("category_name"),
            payload.get("transaction_date"),
            task_id,
            payload.get("items", []),
        )
        exec_result = {"recorded_transaction": recorded["transaction"]}
        summary = (
            f"Disetujui & dicatat: Transaksi {payload.get('transaction_type', '').upper()} "
            f"Rp{float(payload.get('total_amount', 0)):,.0f}."
        )
    elif action == "update_stock":
        restock_items = payload.get("restock_items", [])
        updated_stocks = await asyncio.to_thread(
            repo.apply_restock, business_id, restock_items
        )
        exec_result = {"updated_stocks": updated_stocks}
        summary = (
            f"Disetujui: Pesanan supplier diproses & stok {len(updated_stocks)} produk telah diperbarui."
        )
    else:
        summary = f"Disetujui oleh pemilik bisnis{f': {note}' if note else '.'}"

    merged_payload = {**payload, "approval_note": note, "execution_result": exec_result}
    updated = await asyncio.to_thread(
        repo.update_agent_task,
        task_id,
        "completed",
        summary,
        None,
        merged_payload,
        True,
    )
    await event_bus.emit(
        Event3D(
            run_id=run_id,
            business_id=business_id,
            type="approval.resolved",
            agent_code=agent_code,
            agent_id=agent_id,
            room_node=room_node,
            state="done",
            message=summary,
            payload={"task_id": task_id, "decision": "approve", "result": exec_result},
        ),
        repo=repo,
    )
    # Kembalikan ke idle setelah selesai
    await asyncio.to_thread(
        repo.update_agent_live_status, business_id, agent_id, "idle", "Siap menerima tugas", None
    )
    return updated
