from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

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
    PenjadwalOutput,
    PromoOutput,
)
from be_orchestrator.validators import (
    _match_existing_product,
    format_validation_warning,
    validate_stock_mutations,
    validate_transaction_input,
)
from be_orchestrator.ws.event_bus import event_bus

ASSETS_DIR = Path("generated_assets")


async def _fail_agent_task(
    *,
    run_id: str,
    business_id: str,
    agent_code: str,
    agent_id: int,
    room_node: str,
    task_id: str,
    exc: Exception,
    repo: BusinessRepository,
) -> None:
    err_text = str(exc).strip() or exc.__class__.__name__
    summary = f"Tugas gagal diproses: {err_text}"
    try:
        await asyncio.to_thread(
            repo.update_agent_task,
            task_id,
            "failed",
            summary,
            err_text,
        )
    except Exception:
        pass
    try:
        await event_bus.emit(
            Event3D(
                run_id=run_id,
                business_id=business_id,
                type="agent.state_changed",
                agent_code=agent_code,
                agent_id=agent_id,
                room_node=room_node,
                state="error",
                message=summary,
                payload={"task_id": task_id, "error": err_text},
            ),
            repo=repo,
            current_task_id=task_id,
        )
    except Exception:
        pass

TONE_GUIDANCE: dict[str, str] = {
    "friendly": (
        "ramah, hangat, sopan, dan suportif; gunakan sapaan 'Anda' atau 'Kak' "
        "secara konsisten, bahasa Indonesia sehari-hari yang positif, tanpa slang kasar, "
        "dan boleh memakai maksimal 1 emoji relevan bila sesuai"
    ),
    "casual": (
        "santai, akrab, dan ringan seperti rekan kerja harian; gunakan sapaan "
        "'aku'/'kamu' atau gaya ngobrol santai (misalnya 'nih', 'yuk', 'sip', 'oke'), "
        "dan hindari kalimat kaku atau birokratis"
    ),
    "formal": (
        "profesional, ringkas, sopan, dan baku sesuai EYD; wajib gunakan sapaan "
        "'Saya' dan 'Anda', hindari kata santai atau slang ('aku', 'kamu', 'nih', "
        "'dong', 'yuk', 'banget', 'kak'), dan dilarang memakai emoji"
    ),
}

INDONESIA_TZ_OFFSETS: dict[str, int] = {
    "Asia/Jakarta": 7,
    "Asia/Pontianak": 7,
    "Asia/Makassar": 8,
    "Asia/Ujung_Pandang": 8,
    "Asia/Jayapura": 9,
}


def resolve_business_tz(timezone_name: str | None) -> tzinfo:
    tz_key = (timezone_name or "Asia/Jakarta").strip() or "Asia/Jakarta"
    try:
        return ZoneInfo(tz_key)
    except Exception:
        hours = INDONESIA_TZ_OFFSETS.get(tz_key, 7)
        return timezone(timedelta(hours=hours))


def describe_agent_tone(tone: str | None) -> str:
    return TONE_GUIDANCE.get((tone or "").strip().lower(), TONE_GUIDANCE["friendly"])


def format_business_problems_text(problems: list[dict[str, Any]] | None) -> str:
    if not problems:
        return ""
    lines = []
    for p in problems:
        label = str(p.get("label") or p.get("code") or "").strip()
        if not label:
            continue
        note = str(p.get("note") or "").strip()
        lines.append(f"- {label}" + (f" ({note})" if note else ""))
    return "\n".join(lines)


_ACTION_LABELS = {
    "create_product": "tambah produk baru",
    "add_stock": "penambahan stok",
    "reduce_stock": "pengurangan stok",
    "update_product": "perubahan data produk",
    "delete_product": "hapus produk",
    "adjust_stock": "penyesuaian stok",
    "update_stock": "perubahan stok",
    "set_stock": "atur ulang stok",
}

_TXN_TYPE_LABELS = {
    "income": "pemasukan",
    "expense": "pengeluaran",
}


def _human_action_label(action: str | None) -> str:
    return _ACTION_LABELS.get((action or "").lower(), "perubahan stok")


def _format_draft_mutations_desc(mutations: list[Any], *, include_numbers: bool = False) -> str:
    if len(mutations) > 3:
        actions = {getattr(m, "action", "") for m in mutations}
        if actions == {"delete_product"}:
            return f"hapus {len(mutations)} produk dari daftar stok"
        if actions == {"create_product"}:
            return f"tambah {len(mutations)} produk baru ke daftar stok"
        return f"perubahan pada {len(mutations)} produk di daftar stok"

    parts: list[str] = []
    for m in mutations:
        action = getattr(m, "action", None)
        name = getattr(m, "product_name", "")
        base = f"{_human_action_label(action)} '{name}'"
        if not include_numbers:
            parts.append(base)
            continue

        unit = getattr(m, "unit", None) or "pcs"
        details: list[str] = []
        price = getattr(m, "price", None)
        cost_price = getattr(m, "cost_price", None)
        stock_qty = getattr(m, "stock_qty", None)
        qty_delta = getattr(m, "quantity_delta", None)
        min_stock = getattr(m, "min_stock", None)
        if price is not None:
            details.append(f"Harga Jual: {_fmt_rp(price)}")
        if cost_price is not None:
            details.append(f"Harga Modal: {_fmt_rp(cost_price)}")
        if stock_qty is not None:
            details.append(f"Stok: {float(stock_qty):g} {unit}")
        elif qty_delta is not None:
            details.append(f"Jumlah: {float(qty_delta):g} {unit}")
        if min_stock is not None:
            details.append(f"Min: {float(min_stock):g} {unit}")

        parts.append(f"{base} ({', '.join(details)})" if details else base)
    return ", ".join(parts)


_ESTIMATION_DELEGATION_RE = re.compile(
    r"(perhitungan\s+kamu|perkiraan\s+kamu|estimasi\s+kamu|menurut\s+kamu|"
    r"terserah\s*(kamu|aja|saja)?|isi\s+otomatis|isikan\s+saja|isi\s+saja|"
    r"hitung\s+sendiri|kira[-\s]*kira\s+saja|bebas\s+saja|atur\s+saja|"
    r"sesuai\s+rekomendasi|rekomendasi\s+kamu|kasih\s+harga\s+wajar)",
    re.IGNORECASE,
)


def _extract_numbers_in_text(text: str) -> set[float]:
    nums: set[float] = set()
    for match in re.finditer(r"(\d+(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*(rb|ribu|k|jt|juta)?", text, re.IGNORECASE):
        raw_num = match.group(1)
        suffix = (match.group(2) or "").lower()
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw_num):
            cleaned = raw_num.replace(".", "")
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", raw_num):
            cleaned = raw_num.replace(",", "")
        else:
            cleaned = raw_num.replace(",", ".")
        try:
            val = float(cleaned)
        except ValueError:
            continue
        if suffix in {"rb", "ribu", "k"}:
            val *= 1_000
        elif suffix in {"jt", "juta"}:
            val *= 1_000_000
        nums.add(val)
    return nums


def _is_stock_mutation_ai_estimated(
    gudang_out: GudangOutput, user_message: str, mut_list: list[dict[str, Any]]
) -> bool:
    if getattr(gudang_out, "uses_estimated_values", False):
        return True
    if not _ESTIMATION_DELEGATION_RE.search(user_message or ""):
        return False

    explicit_nums = _extract_numbers_in_text(user_message or "")
    for mut in mut_list:
        for key in ("price", "cost_price", "stock_qty", "min_stock", "quantity_delta"):
            val = mut.get(key)
            if val is None:
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if not any(abs(fval - n) < 1e-6 for n in explicit_nums):
                return True
    return False


def _is_kasir_amount_ai_estimated(
    extraction: Any,
    user_message: str,
    receipt_image_b64: str | None,
) -> bool:
    if getattr(extraction, "uses_estimated_amount", False):
        return True
    if receipt_image_b64:
        return False
    if not _ESTIMATION_DELEGATION_RE.search(user_message or ""):
        return False
    explicit_nums = _extract_numbers_in_text(user_message or "")
    amt = float(getattr(extraction, "total_amount", 0) or 0)
    if amt > 0 and not any(abs(amt - n) < 1e-6 for n in explicit_nums):
        return True
    return False


def _human_txn_label(txn_type: str | None) -> str:
    return _TXN_TYPE_LABELS.get((txn_type or "").lower(), "transaksi")


def _fmt_rp(val: float | int | None) -> str:
    return f"Rp {float(val or 0):,.0f}".replace(",", ".")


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
            f"Jual {_fmt_rp(price)} | Modal {_fmt_rp(cost)} | Stok: {stock} (Min: {min_s}){low_flag}"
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
            f"{_fmt_rp(float(t.get('amount') or 0))} — {t.get('description') or '-'}"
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

    try:
        extraction = await asyncio.to_thread(
            extract_receipt_multimodal,
            f"Instruksi Manager: {instruction}\nPesan User: {user_message}\nKonteks Sebelumnya: {shared_context}",
            products_txt,
            categories_txt,
            receipt_image_b64,
            receipt_mime_type,
        )
        payload_data = extraction.model_dump()

        txn_errors = validate_transaction_input(
            amount=extraction.total_amount,
            description=extraction.description,
            transaction_date=extraction.transaction_date,
        )
        if txn_errors:
            warning = format_validation_warning(txn_errors, context="transaksi keuangan")
            clarification_data = {
                "needs_clarification": True,
                "validation_errors": txn_errors,
                "clarification_form": {
                    "kind": "keuangan",
                    "action": "create_transaction",
                    "errors": txn_errors,
                    "prefill": {
                        "transaction_type": extraction.transaction_type,
                        "total_amount": (
                            extraction.total_amount
                            if extraction.total_amount and extraction.total_amount > 0
                            else None
                        ),
                        "description": extraction.description or "",
                        "category_name": extraction.category_name or "",
                        "transaction_date": extraction.transaction_date or "",
                    },
                },
            }
            await asyncio.to_thread(
                repo.update_agent_task,
                task_id,
                "failed",
                warning,
                None,
                clarification_data,
            )
            await event_bus.emit(
                Event3D(
                    run_id=run_id,
                    business_id=business_id,
                    type="agent.state_changed",
                    agent_code="kasir_agent",
                    agent_id=agent_id,
                    room_node=room_node,
                    state="idle",
                    message=warning,
                    payload={
                        "task_id": task_id,
                        "needs_clarification": True,
                        "validation_errors": txn_errors,
                    },
                ),
                repo=repo,
                current_task_id=task_id,
            )
            return {
                "task_id": task_id,
                "status": "needs_clarification",
                "requires_approval": False,
                "summary": warning,
                "data": clarification_data,
            }

        is_kasir_estimated = _is_kasir_amount_ai_estimated(
            extraction, user_message, receipt_image_b64
        )
        if is_kasir_estimated or autonomy_mode == "ask_first":
            txn_label = _human_txn_label(extraction.transaction_type)
            if is_kasir_estimated:
                summary = (
                    f"Usulan perkiraan transaksi AI (belum disimpan ke kas): pencatatan {txn_label} sebesar "
                    f"{_fmt_rp(extraction.total_amount)} ({extraction.description}). "
                    "Silakan tekan Setujui jika sesuai, atau Tolak untuk mengisi nominal pasti."
                )
            else:
                summary = (
                    f"Saya sudah menyiapkan draf pencatatan {txn_label} sebesar "
                    f"{_fmt_rp(extraction.total_amount)} ({extraction.description}), menunggu persetujuan Anda."
                )
            draft_payload = {**payload_data, "is_ai_estimated": is_kasir_estimated}
            await asyncio.to_thread(
                repo.update_agent_task,
                task_id,
                "awaiting_approval",
                summary,
                None,
                draft_payload,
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
                    payload={"task_id": task_id, "action": "create_transaction", "draft": draft_payload},
                ),
                repo=repo,
                current_task_id=task_id,
            )
            return {
                "task_id": task_id,
                "status": "awaiting_approval",
                "requires_approval": True,
                "summary": summary,
                "data": draft_payload,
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
        txn_label = _human_txn_label(extraction.transaction_type)
        summary = (
            f"Catatan {txn_label} sebesar {_fmt_rp(extraction.total_amount)} "
            f"('{extraction.description}') sudah berhasil disimpan ke buku kas."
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
    except Exception as exc:
        await _fail_agent_task(
            run_id=run_id,
            business_id=business_id,
            agent_code="kasir_agent",
            agent_id=agent_id,
            room_node=room_node,
            task_id=task_id,
            exc=exc,
            repo=repo,
        )
        raise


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

    try:
        txns = await asyncio.to_thread(repo.get_recent_transactions, business_id, 30)
        stats = _format_transactions_summary(txns)

        llm = get_chat_model(temperature=0.2)
        resp = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        f"Kamu adalah Agen Akuntan UMKM profesional dengan gaya bahasa {describe_agent_tone(tone)}. "
                        "Susun ringkasan laporan keuangan harian dan 7 hari terakhir secara akurat "
                        "berdasarkan angka nyata dari database berikut."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Instruksi: {instruction}\nPertanyaan User: {user_message}\n"
                        f"Konteks Agent Lain: {shared_context}\n\n"
                        f"Rekap Hari Ini: Pemasukan {_fmt_rp(stats['income_today'])}, "
                        f"Pengeluaran {_fmt_rp(stats['expense_today'])}, Arus Kas Bersih {_fmt_rp(stats['net_today'])}\n"
                        f"Rekap 7 Hari Terakhir: Pemasukan {_fmt_rp(stats['income_7d'])}, "
                        f"Pengeluaran {_fmt_rp(stats['expense_7d'])}, Arus Kas Bersih {_fmt_rp(stats['net_7d'])}\n"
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
            f"Laporan keuangan selesai: Arus kas bersih 7 hari {_fmt_rp(stats['net_7d'])} "
            f"(Pemasukan {_fmt_rp(stats['income_7d'])} vs Pengeluaran {_fmt_rp(stats['expense_7d'])})."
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
    except Exception as exc:
        await _fail_agent_task(
            run_id=run_id,
            business_id=business_id,
            agent_code="akuntan_agent",
            agent_id=agent_id,
            room_node=room_node,
            task_id=task_id,
            exc=exc,
            repo=repo,
        )
        raise


def _format_stock_mutation_summary(mut_res: dict[str, Any], fallback: str = "") -> str:
    parts: list[str] = []
    for c in mut_res.get("created") or []:
        parts.append(
            f"Menu/barang baru '{c['product_name']}' berhasil ditambahkan "
            f"(Stok: {c['stock_qty']:g} {c.get('unit') or 'pcs'}, Min: {c['min_stock']:g}, Harga: {_fmt_rp(float(c.get('price') or 0))})."
        )
    for u in mut_res.get("updated") or []:
        parts.append(
            f"Stok '{u['product_name']}' diperbarui dari {float(u['old_stock']):g} menjadi {float(u['new_stock']):g} {u.get('unit') or 'pcs'} "
            f"(Harga: {_fmt_rp(float(u.get('price') or 0))}, Min: {float(u.get('min_stock') or 0):g})."
        )
    for d in mut_res.get("deleted") or []:
        parts.append(f"Produk '{d['product_name']}' dihapus dari daftar stok.")
    for s in mut_res.get("skipped") or []:
        parts.append(str(s))
    return " ".join(parts) if parts else (fallback or "Data stok berhasil diperbarui.")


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
    autonomy_mode: str = "allow_all",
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
        "Kelola menu, inventaris stok & gudang",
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
            message="Memproses data menu & inventaris stok barang...",
            payload={"task_id": task_id},
        ),
        repo=repo,
        current_task_id=task_id,
    )

    try:
        products = await asyncio.to_thread(repo.get_products, business_id)
        products_txt = _format_products_for_prompt(products)

        llm = get_structured_chat_model(GudangOutput, temperature=0.1)
        gudang_out: GudangOutput = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        f"Kamu adalah Agen Gudang & Inventaris Menu untuk usaha '{business_name}'.\n"
                        "Tentukan `intent` secara presisi dari perintah user:\n"
                        "1. `direct_mutation`: Gunakan jika user meminta:\n"
                        "   - Menambah menu baru / produk baru / barang baru -> `action='create_product'` "
                        "(isi `product_name`, `stock_qty` stok awal bila disebut user atau `null` jika tidak disebut, "
                        "`min_stock` bila disebut user atau `null`, `price` harga jual Rp bila disebut user atau `null`, "
                        "`cost_price` harga modal/HPP bila disebut, `unit` seperti pcs/cup/porsi/bungkus/botol/gram/kg/liter/ml). "
                        "PENTING: JANGAN mengarang atau mengisi angka default sendiri jika user tidak menyebutkan harga atau jumlah stok—biarkan `null`! "
                        "TETAP pilih `intent='direct_mutation'` dan isi `mutations` dengan `product_name` serta `null` untuk field yang belum disebut—"
                        "JANGAN pindah ke `intent='info_only'` hanya karena data belum lengkap, karena sistem akan otomatis memunculkan formulir klarifikasi ke user. "
                        "Namun jika user SECARA EKSPLISIT meminta kamu memperkirakan/menghitung sendiri angkanya "
                        "(misalnya 'sesuai perhitungan kamu', 'perkirakan saja', 'terserah kamu'), set `uses_estimated_values=True` "
                        "dan isi usulan angka yang wajar pada `mutations` (sistem akan meminta konfirmasi Setuju/Tolak pemilik sebelum menyimpan).\n"
                        "   - Menambah jumlah stok barang yang sudah ada (mis. 'tambah stok X 5 biji') -> `action='add_stock'`, isi `quantity_delta`.\n"
                        "   - Mengurangi stok barang rusak/terpakai -> `action='reduce_stock'`, isi `quantity_delta`.\n"
                        "   - Mengubah angka stok eksak, harga jual, HPP, batas minimum, atau nama barang -> `action='update_product'`.\n"
                        "   - Menghapus barang/menu dari stok -> `action='delete_product'`.\n"
                        "   PENTING untuk `direct_mutation`:\n"
                        "   - JANGAN mencampur produk lain yang tidak diminta user ke dalam `mutations` atau `restock_items`!\n"
                        "   - Set `needs_restock=False` dan kosongkan `restock_items`.\n"
                        "   - Jika user berkata 'tambah stok barang X biji' tanpa menyebut nama barang dan di Data Stok hanya ada 1 produk, gunakan nama produk tunggal tersebut. "
                        "Namun jika ada >1 produk dan tidak jelas produk mana yang dimaksud, pilih `intent='info_only'` dan tanyakan nama produknya di `summary`.\n"
                        "2. `audit_po`: Gunakan HANYA jika user meminta mengecek/mengaudit stok menipis atau membuat draf PO pesanan ke supplier. "
                        "Periksa produk dengan [STOK MENIPIS!] atau stok 0, isi `needs_restock=True`, `restock_items`, dan `supplier_message_draft`.\n"
                        "3. `info_only`: Gunakan HANYA jika user bertanya daftar/jumlah stok tanpa bermaksud mengubah data (atau saat nama produk tidak disebut sama sekali pada tambah/kurang stok dan produk > 1)."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Instruksi Manager: {instruction}\nPesan Asli User: {user_message}\n"
                        f"Konteks Agent Lain: {shared_context}\n\n"
                        f"Data Stok Saat Ini ({len(products)} produk):\n{products_txt}"
                    )
                ),
            ]
        )
        out_dict = gudang_out.model_dump()

        # JALUR 1: Mutasi langsung menu / stok oleh pemilik usaha
        if gudang_out.intent == "direct_mutation" and gudang_out.mutations:
            mut_list = [m.model_dump() for m in gudang_out.mutations]
            stock_errors = validate_stock_mutations(mut_list, existing_products=products)
            if stock_errors:
                warning = format_validation_warning(stock_errors, context="stok barang")
                first_mut = mut_list[0]
                raw_action = str(first_mut.get("action") or "create_product").lower()
                raw_name = str(first_mut.get("product_name") or "").strip()
                is_unmatched_new = (
                    raw_action in {"add_stock", "update_product"}
                    and bool(raw_name)
                    and _match_existing_product(products, raw_name) is None
                )
                form_action = "create_product" if is_unmatched_new else raw_action
                eff_stock_qty = (
                    first_mut.get("stock_qty")
                    if first_mut.get("stock_qty") is not None
                    else (first_mut.get("quantity_delta") if is_unmatched_new else None)
                )
                clarification_data = {
                    "needs_clarification": True,
                    "validation_errors": stock_errors,
                    "clarification_form": {
                        "kind": "stok",
                        "action": form_action,
                        "errors": stock_errors,
                        "prefill": {
                            "product_name": raw_name,
                            "new_name": first_mut.get("new_name") or "",
                            "price": first_mut.get("price"),
                            "cost_price": first_mut.get("cost_price"),
                            "stock_qty": eff_stock_qty,
                            "min_stock": first_mut.get("min_stock"),
                            "quantity_delta": first_mut.get("quantity_delta"),
                            "unit": first_mut.get("unit") or "pcs",
                        },
                    },
                }
                await asyncio.to_thread(
                    repo.update_agent_task,
                    task_id,
                    "failed",
                    warning,
                    None,
                    clarification_data,
                )
                await event_bus.emit(
                    Event3D(
                        run_id=run_id,
                        business_id=business_id,
                        type="agent.state_changed",
                        agent_code="gudang_agent",
                        agent_id=agent_id,
                        room_node=room_node,
                        state="idle",
                        message=warning,
                        payload={
                            "task_id": task_id,
                            "needs_clarification": True,
                            "validation_errors": stock_errors,
                        },
                    ),
                    repo=repo,
                    current_task_id=task_id,
                )
                return {
                    "task_id": task_id,
                    "status": "needs_clarification",
                    "requires_approval": False,
                    "summary": warning,
                    "data": clarification_data,
                }

            is_ai_estimated = _is_stock_mutation_ai_estimated(
                gudang_out, user_message, mut_list
            )
            if is_ai_estimated or autonomy_mode == "ask_first":
                draft_desc = _format_draft_mutations_desc(
                    gudang_out.mutations, include_numbers=True
                )
                if is_ai_estimated:
                    summary = (
                        f"Usulan perkiraan AI (belum disimpan ke inventaris): {draft_desc}. "
                        "Silakan tekan Setujui jika angka rekomendasi ini sesuai, atau Tolak untuk mengisi angka sendiri."
                    )
                else:
                    summary = (
                        f"Saya sudah menyiapkan draf {draft_desc}, silakan konfirmasi jika ingin langsung disimpan."
                    )
                draft_data = {**out_dict, "is_ai_estimated": is_ai_estimated}
                await asyncio.to_thread(
                    repo.update_agent_task,
                    task_id,
                    "awaiting_approval",
                    summary,
                    None,
                    draft_data,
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
                        payload={"task_id": task_id, "action": "update_stock", "draft": draft_data},
                    ),
                    repo=repo,
                    current_task_id=task_id,
                )
                return {
                    "task_id": task_id,
                    "status": "awaiting_approval",
                    "requires_approval": True,
                    "summary": summary,
                    "data": draft_data,
                }

            # Mode allow_all -> langsung eksekusi ke public.products di Supabase!
            mut_res = await asyncio.to_thread(
                repo.apply_stock_mutations, business_id, mut_list, task_id
            )
            summary = _format_stock_mutation_summary(mut_res, gudang_out.summary)
            merged_data = {**out_dict, "execution_result": mut_res}
            await asyncio.to_thread(
                repo.update_agent_task,
                task_id,
                "completed",
                summary,
                None,
                merged_data,
            )
            await event_bus.emit(
                Event3D(
                    run_id=run_id,
                    business_id=business_id,
                    type="artifact.created",
                    agent_code="gudang_agent",
                    agent_id=agent_id,
                    room_node=room_node,
                    state="done",
                    message=summary,
                    payload={"task_id": task_id, "stock_mutated": True, "result": mut_res},
                ),
                repo=repo,
            )
            return {
                "task_id": task_id,
                "status": "completed",
                "requires_approval": False,
                "summary": summary,
                "data": merged_data,
            }

        # JALUR 2: Audit stok menipis & Draf PO ke supplier (selalu minta konfirmasi sebelum order)
        if gudang_out.intent == "audit_po" and gudang_out.needs_restock and gudang_out.restock_items:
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
    except Exception as exc:
        await _fail_agent_task(
            run_id=run_id,
            business_id=business_id,
            agent_code="gudang_agent",
            agent_id=agent_id,
            room_node=room_node,
            task_id=task_id,
            exc=exc,
            repo=repo,
        )
        raise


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
    business_problems: list[dict[str, Any]] | None = None,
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

    try:
        products = await asyncio.to_thread(repo.get_products, business_id)
        txns = await asyncio.to_thread(repo.get_recent_transactions, business_id, 30)
        stats = _format_transactions_summary(txns)
        products_txt = _format_products_for_prompt(products)

        problems_txt = format_business_problems_text(business_problems)
        problems_block = f"\n\nPrioritas Masalah UMKM Pemilik:\n{problems_txt}" if problems_txt else ""

        llm = get_chat_model(temperature=0.25)
        resp = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        f"Kamu adalah Agen Analis Bisnis UMKM '{business_name}' dengan gaya bahasa {describe_agent_tone(tone)}. "
                        "Analisis: (1) Perbandingan omzet 7 hari terakhir vs minggu sebelumnya, "
                        "(2) Produk bermargin tinggi atau stok berlebih yang potensial didorong promo, "
                        "(3) Risiko kehabisan stok yang menghambat penjualan, dan (4) 3 saran taktis konkret "
                        "yang selaras dengan prioritas masalah bisnis pemilik."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Instruksi: {instruction}\nPertanyaan User: {user_message}\n"
                        f"Konteks Agent Lain: {shared_context}{problems_block}\n\n"
                        f"Omzet 7 Hari Terakhir: {_fmt_rp(stats['income_7d'])} (Minggu sebelumnya: {_fmt_rp(stats['income_prev_7d'])})\n"
                        f"Pengeluaran 7 Hari Terakhir: {_fmt_rp(stats['expense_7d'])}\n"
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
    except Exception as exc:
        await _fail_agent_task(
            run_id=run_id,
            business_id=business_id,
            agent_code="analis_agent",
            agent_id=agent_id,
            room_node=room_node,
            task_id=task_id,
            exc=exc,
            repo=repo,
        )
        raise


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

    try:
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
                f"- **{s.product_name}**: Harga Normal {_fmt_rp(s.normal_price)} → "
                f"Promo {_fmt_rp(s.promo_price)} (Diskon {s.discount_percent:.0f}%) | "
                f"HPP {_fmt_rp(s.cost_price)} | Margin Bersih {_fmt_rp(s.net_margin_per_unit)}/unit ({s.net_margin_percent:.1f}%) — {s.rationale}"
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
    except Exception as exc:
        await _fail_agent_task(
            run_id=run_id,
            business_id=business_id,
            agent_code="promo_agent",
            agent_id=agent_id,
            room_node=room_node,
            task_id=task_id,
            exc=exc,
            repo=repo,
        )
        raise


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

    try:
        products = await asyncio.to_thread(repo.get_products, business_id)
        products_txt = _format_products_for_prompt(products)

        llm = get_structured_chat_model(CopywriterOutput, temperature=0.6)
        copy_out: CopywriterOutput = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        f"Kamu adalah Agen Copywriter kreatif untuk UMKM '{business_name}' dengan gaya bahasa {describe_agent_tone(tone)}. "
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

        local_poster_path = ASSETS_DIR / poster_asset["file_name"]
        poster_mime = "image/jpeg" if poster_asset.get("format") == "jpg" else "image/png"
        uploaded = await asyncio.to_thread(
            repo.upload_poster_to_storage,
            business_id,
            local_poster_path,
            poster_mime,
        )
        poster_url = (
            uploaded["public_url"]
            if uploaded and uploaded.get("public_url")
            else poster_asset["url"]
        )
        poster_file_id = uploaded.get("file_id") if uploaded else None
        if uploaded and uploaded.get("public_url"):
            poster_asset["url"] = poster_url
            poster_asset["wa_url"] = poster_url
            poster_asset["storage_path"] = uploaded.get("storage_path", "")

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
            poster_url,
            poster_file_id,
        )

        out_dict = {
            **copy_out.model_dump(),
            "poster": poster_asset,
            "caption_content_id": caption_saved["id"],
            "poster_content_id": poster_saved["id"],
        }
        summary = f"Caption promosi '{copy_out.title}' dan desain posternya siap digunakan."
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
    except Exception as exc:
        await _fail_agent_task(
            run_id=run_id,
            business_id=business_id,
            agent_code="copywriter_agent",
            agent_id=agent_id,
            room_node=room_node,
            task_id=task_id,
            exc=exc,
            repo=repo,
        )
        raise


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
    work_hours_note: str = "",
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

    try:
        products = await asyncio.to_thread(repo.get_products, business_id)
        products_txt = _format_products_for_prompt(products)

        work_note_clause = f"\nStatus Jam Operasional: {work_hours_note}" if work_hours_note else ""
        llm = get_chat_model(temperature=0.3)
        resp = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        f"Kamu adalah Agen Customer Service '{business_info.get('name')}' dengan gaya bahasa {describe_agent_tone(tone)}. "
                        "Jawab pertanyaan pelanggan secara ramah, jujur berdasarkan stok nyata (jika stok 0 katakan sedang habis "
                        "dan tawarkan alternatif yang tersedia). Jangan mengarang harga."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Profil Toko: Alamat={business_info.get('address') or '-'}, Kota={business_info.get('city') or '-'}, "
                        f"Telp={business_info.get('phone') or '-'}{work_note_clause}\n"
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
    except Exception as exc:
        await _fail_agent_task(
            run_id=run_id,
            business_id=business_id,
            agent_code="balas_chat_agent",
            agent_id=agent_id,
            room_node=room_node,
            task_id=task_id,
            exc=exc,
            repo=repo,
        )
        raise


def _format_penjadwal_markdown(out: PenjadwalOutput, business_name: str) -> str:
    lines = [f"# {out.title} — {business_name}\n", f"{out.summary}\n"]
    if out.schedule_entries:
        lines.append("## Rincian Jadwal & Antrean")
        for idx, item in enumerate(out.schedule_entries, start=1):
            when_parts = [p for p in (item.scheduled_date, item.scheduled_time) if p]
            when_label = " · ".join(when_parts) if when_parts else "Waktu fleksibel"
            svc = f" — {item.service_or_item}" if item.service_or_item else ""
            note = f" ({item.notes})" if item.notes else ""
            lines.append(f"{idx}. **{item.customer_or_topic}**{svc} | `{when_label}`{note}")
    return "\n".join(lines).strip()


# ============================================================================
# 8. AGEN PENJADWAL (Operasional - Room_Stock)
# ============================================================================
async def run_penjadwal_agent(
    *,
    run_id: str,
    business_id: str,
    business_info: dict[str, Any],
    preferences: dict[str, Any],
    agent_meta: dict[str, Any],
    instruction: str,
    user_message: str,
    shared_context: str,
    autonomy_mode: str,
    tone: str,
    origin_message_id: int | None,
    repo: BusinessRepository,
) -> dict[str, Any]:
    agent_id = agent_meta["id"]
    room_node = agent_meta["room_node"]
    business_name = str(business_info.get("name") or "UMKM")
    tz_name = str(business_info.get("timezone") or "Asia/Jakarta")
    local_now = datetime.now(resolve_business_tz(tz_name))
    today_str = local_now.strftime("%Y-%m-%d (%A, %H:%M)")

    task = await asyncio.to_thread(
        repo.create_agent_task,
        business_id,
        agent_id,
        "other",
        "Mengatur jadwal booking, pesanan & pengingat operasional",
        {"instruction": instruction},
        "in_progress",
        False,
        origin_message_id,
    )
    task_id = task["id"]
    try:
        await event_bus.emit(
            Event3D(
                run_id=run_id,
                business_id=business_id,
                type="agent.state_changed",
                agent_code="penjadwal_agent",
                agent_id=agent_id,
                room_node=room_node,
                state="working",
                message="Menyusun jadwal booking, antrean pesanan & pengingat rutin...",
                payload={"task_id": task_id},
            ),
            repo=repo,
            current_task_id=task_id,
        )

        current_report_sched = await asyncio.to_thread(repo.get_report_schedule, business_id)
        recent_tasks = await asyncio.to_thread(repo.list_business_tasks, business_id, None, 15)
        schedule_history_lines: list[str] = []
        for t in recent_tasks:
            ag_code = (t.get("agents") or {}).get("code")
            if ag_code == "penjadwal_agent" and t.get("id") != task_id:
                schedule_history_lines.append(
                    f"- [{t.get('status')}] {t.get('title')}: {t.get('result_summary') or '-'}"
                )
        schedule_history_txt = (
            "\n".join(schedule_history_lines[:8])
            if schedule_history_lines
            else "(Belum ada riwayat jadwal tersimpan)"
        )

        work_start_cur = str(preferences.get("work_start") or "08:00")[:5]
        work_end_cur = str(preferences.get("work_end") or "17:00")[:5]
        rep_status_txt = (
            f"Aktif pukul {str(current_report_sched.get('send_time') or '20:00')[:5]}"
            if current_report_sched and current_report_sched.get("is_active")
            else "Nonaktif"
        )

        llm = get_structured_chat_model(PenjadwalOutput, temperature=0.2)
        sched_out: PenjadwalOutput = await llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        f"Kamu adalah Agen Penjadwal Operasional untuk usaha '{business_name}' "
                        f"dengan gaya bahasa {describe_agent_tone(tone)}.\n"
                        "Tugasmu mengatur jadwal booking pelanggan, antrean pesanan, pengingat tugas rutin, "
                        "jam kerja operasional, serta jadwal pengiriman laporan harian.\n"
                        "Pilih `intent` yang paling tepat:\n"
                        "1. `create_booking_or_schedule`: Jika user meminta mencatat/membuat jadwal booking pelanggan, "
                        "antrean pesanan, jadwal produksi/pengiriman, shift, atau pengingat tugas rutin. "
                        "Lengkapi `schedule_entries` dengan tanggal YYYY-MM-DD (hitung relatif dari waktu lokal saat ini bila user menyebut 'besok'/'lusa') dan jam HH:MM.\n"
                        "2. `update_report_schedule`: Jika user meminta mengaktifkan, menonaktifkan, atau mengubah jam pengiriman laporan harian otomatis "
                        "(isi `report_is_active` dan `report_send_time` format HH:MM).\n"
                        "3. `update_work_hours`: Jika user meminta mengubah jam kerja/operasional kantor atau toko "
                        "(isi `work_start` dan `work_end` format HH:MM).\n"
                        "4. `info_only`: Jika user hanya bertanya jadwal yang ada, jam kerja saat ini, atau jadwal laporan harian tanpa mengubah data."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Waktu Lokal Saat Ini: {today_str} ({tz_name})\n"
                        f"Jam Operasional Saat Ini: {work_start_cur} – {work_end_cur}\n"
                        f"Jadwal Laporan Harian Saat Ini: {rep_status_txt}\n"
                        f"Riwayat Jadwal/Booking Terakhir:\n{schedule_history_txt}\n\n"
                        f"Instruksi Manager: {instruction}\n"
                        f"Pesan User: {user_message}\n"
                        f"Konteks Agent Lain: {shared_context}"
                    )
                ),
            ]
        )

        out_dict = sched_out.model_dump()
        out_dict["penjadwal_operation"] = sched_out.intent

        if sched_out.intent != "info_only" and autonomy_mode == "ask_first":
            draft_summary = (
                f"Draf penjadwalan '{sched_out.title}' sudah disiapkan ({sched_out.summary}). "
                "Menunggu persetujuan Anda untuk diterapkan."
            )
            await asyncio.to_thread(
                repo.update_agent_task,
                task_id,
                "awaiting_approval",
                draft_summary,
                None,
                out_dict,
            )
            await event_bus.emit(
                Event3D(
                    run_id=run_id,
                    business_id=business_id,
                    type="approval.required",
                    agent_code="penjadwal_agent",
                    agent_id=agent_id,
                    room_node=room_node,
                    state="waiting_approval",
                    message=draft_summary,
                    payload={"task_id": task_id, "action": "other", "draft": out_dict},
                ),
                repo=repo,
                current_task_id=task_id,
            )
            return {
                "task_id": task_id,
                "status": "awaiting_approval",
                "requires_approval": True,
                "summary": draft_summary,
                "data": out_dict,
            }

        exec_extra: dict[str, Any] = {}
        summary = sched_out.summary

        if sched_out.intent == "update_report_schedule":
            next_active = True if sched_out.report_is_active is None else bool(sched_out.report_is_active)
            next_time = (sched_out.report_send_time or "20:00").strip()[:5]
            saved_sched = await asyncio.to_thread(
                repo.upsert_report_schedule, business_id, next_active, next_time
            )
            exec_extra["report_schedule"] = saved_sched
            summary = (
                f"Jadwal laporan harian otomatis diatur menjadi aktif pukul {next_time}."
                if next_active
                else "Jadwal pengiriman laporan harian otomatis telah dinonaktifkan."
            )
        elif sched_out.intent == "update_work_hours" and sched_out.work_start and sched_out.work_end:
            ws = sched_out.work_start.strip()[:5]
            we = sched_out.work_end.strip()[:5]
            saved_prefs = await asyncio.to_thread(
                repo.update_preferences, business_id, None, None, ws, we
            )
            exec_extra["preferences"] = saved_prefs
            summary = f"Jam kerja operasional berhasil diperbarui menjadi {ws}–{we}."
        elif sched_out.intent == "create_booking_or_schedule":
            doc_body = _format_penjadwal_markdown(sched_out, business_name)
            saved_doc = await asyncio.to_thread(
                repo.save_generated_content,
                business_id,
                agent_id,
                task_id,
                "document",
                sched_out.title,
                doc_body,
            )
            exec_extra["content_id"] = saved_doc["id"]

        merged_out = {**out_dict, **exec_extra}
        await asyncio.to_thread(
            repo.update_agent_task, task_id, "completed", summary, None, merged_out
        )
        evt_type = "artifact.created" if "content_id" in exec_extra else "agent.state_changed"
        await event_bus.emit(
            Event3D(
                run_id=run_id,
                business_id=business_id,
                type=evt_type,  # type: ignore[arg-type]
                agent_code="penjadwal_agent",
                agent_id=agent_id,
                room_node=room_node,
                state="done",
                message=summary,
                payload={"task_id": task_id, **exec_extra},
            ),
            repo=repo,
        )
        return {
            "task_id": task_id,
            "status": "completed",
            "requires_approval": False,
            "summary": summary,
            "data": merged_out,
        }
    except Exception as exc:
        await _fail_agent_task(
            run_id=run_id,
            business_id=business_id,
            agent_code="penjadwal_agent",
            agent_id=agent_id,
            room_node=room_node,
            task_id=task_id,
            exc=exc,
            repo=repo,
        )
        raise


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
    if repo.authenticated_user_id:
        allowed_biz_id = await asyncio.to_thread(repo.resolve_business_id, business_id)
        if allowed_biz_id != business_id:
            raise ValueError("Anda tidak memiliki akses untuk memproses tugas bisnis lain.")

    agent_id = task["agent_id"]
    agent_info = task.get("agents") or {}
    agent_code = agent_info.get("code", "kasir_agent")
    room_node = agent_info.get("room_node", "Room_Finance")
    payload = task.get("payload") or {}
    action = task["action"]
    run_id = f"hitl_{task_id[:8]}"

    if decision == "reject":
        summary = f"Ditolak oleh pemilik bisnis{f': {note}' if note else '.'}"
        rejected_payload = {**payload, "approval_note": note} if note else None
        updated = await asyncio.to_thread(
            repo.update_agent_task, task_id, "rejected", summary, None, rejected_payload, True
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
        txn_label = _human_txn_label(payload.get("transaction_type"))
        summary = (
            f"Disetujui dan dicatat: {txn_label} sebesar "
            f"{_fmt_rp(float(payload.get('total_amount', 0)))}."
        )
    elif action == "update_stock":
        mutations = payload.get("mutations") or []
        restock_items = payload.get("restock_items") or []
        if mutations:
            mut_res = await asyncio.to_thread(
                repo.apply_stock_mutations, business_id, mutations, task_id
            )
            exec_result = {"stock_mutations": mut_res}
            summary = f"Disetujui: {_format_stock_mutation_summary(mut_res)}"
        else:
            updated_stocks = await asyncio.to_thread(
                repo.apply_restock, business_id, restock_items, task_id
            )
            exec_result = {"updated_stocks": updated_stocks}
            summary = (
                f"Disetujui: Pesanan supplier diproses & stok {len(updated_stocks)} produk telah diperbarui."
            )
    elif agent_code == "penjadwal_agent" or payload.get("penjadwal_operation"):
        op = str(payload.get("penjadwal_operation") or payload.get("intent") or "")
        if op == "update_report_schedule":
            next_active = (
                True
                if payload.get("report_is_active") is None
                else bool(payload.get("report_is_active"))
            )
            next_time = str(payload.get("report_send_time") or "20:00").strip()[:5]
            saved_sched = await asyncio.to_thread(
                repo.upsert_report_schedule, business_id, next_active, next_time
            )
            exec_result = {"report_schedule": saved_sched}
            summary = (
                f"Disetujui: Jadwal laporan harian aktif pukul {next_time}."
                if next_active
                else "Disetujui: Jadwal laporan harian otomatis dinonaktifkan."
            )
        elif op == "update_work_hours" and payload.get("work_start") and payload.get("work_end"):
            ws = str(payload["work_start"]).strip()[:5]
            we = str(payload["work_end"]).strip()[:5]
            saved_prefs = await asyncio.to_thread(
                repo.update_preferences, business_id, None, None, ws, we
            )
            exec_result = {"preferences": saved_prefs}
            summary = f"Disetujui: Jam operasional diperbarui menjadi {ws}–{we}."
        else:
            parsed_out = PenjadwalOutput.model_validate(payload)
            ctx = await asyncio.to_thread(repo.get_business_context, business_id)
            biz_name = str((ctx.get("business") or {}).get("name") or "UMKM")
            doc_body = _format_penjadwal_markdown(parsed_out, biz_name)
            saved_doc = await asyncio.to_thread(
                repo.save_generated_content,
                business_id,
                agent_id,
                task_id,
                "document",
                parsed_out.title,
                doc_body,
            )
            exec_result = {"content_id": saved_doc["id"]}
            summary = f"Disetujui: {parsed_out.summary}"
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
