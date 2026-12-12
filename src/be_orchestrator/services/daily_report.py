from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage

from be_orchestrator.agents.llm import extract_text_content, get_chat_model
from be_orchestrator.agents.specialists import (
    _fmt_rp,
    _format_products_for_prompt,
    _format_transactions_summary,
    describe_agent_tone,
    format_business_problems_text,
    resolve_business_tz,
)
from be_orchestrator.config import get_settings
from be_orchestrator.db.supabase_client import BusinessRepository, get_supabase_client
from be_orchestrator.integrations.whatsapp import format_reply_for_whatsapp, send_wa_text
from be_orchestrator.schemas import Event3D
from be_orchestrator.ws.event_bus import event_bus

logger = logging.getLogger(__name__)


def _build_deterministic_report_markdown(
    *,
    business_name: str,
    date_str: str,
    stats: dict[str, Any],
    low_stock_items: list[dict[str, Any]],
    problems: list[dict[str, Any]],
) -> str:
    low_lines = (
        "\n".join(
            f"- **{p['name']}**: sisa `{p.get('stock_qty', 0)} {p.get('unit') or 'pcs'}` "
            f"(minimum `{p.get('min_stock', 0)}`)"
            for p in low_stock_items
        )
        if low_stock_items
        else "- Seluruh stok barang utama masih dalam batas aman."
    )
    problems_txt = format_business_problems_text(problems)
    problems_section = f"\n\n## Fokus Prioritas Usaha\n{problems_txt}" if problems_txt else ""

    return (
        f"# Laporan Harian Otomatis — {business_name} ({date_str})\n\n"
        "## Ringkasan Keuangan Hari Ini\n"
        f"- Pemasukan: {_fmt_rp(stats['income_today'])}\n"
        f"- Pengeluaran: {_fmt_rp(stats['expense_today'])}\n"
        f"- Arus Kas Bersih: {_fmt_rp(stats['net_today'])}\n\n"
        "## Rekap 7 Hari Terakhir\n"
        f"- Pemasukan 7 hari: {_fmt_rp(stats['income_7d'])}\n"
        f"- Pengeluaran 7 hari: {_fmt_rp(stats['expense_7d'])}\n"
        f"- Arus Kas Bersih 7 hari: {_fmt_rp(stats['net_7d'])}\n\n"
        f"## Peringatan Stok Menipis\n{low_lines}"
        f"{problems_section}\n"
    )


async def generate_and_archive_daily_report(
    business_id: str,
    repo: BusinessRepository,
    *,
    date_label: str | None = None,
) -> dict[str, Any]:
    """Menyusun ringkasan laporan harian (F-41) dan menyimpannya ke Arsip (generated_content)."""
    ctx = await asyncio.to_thread(repo.get_business_context, business_id)
    biz = ctx["business"]
    biz_name = biz.get("name") or "Usaha UMKM"
    tz_name = biz.get("timezone") or "Asia/Jakarta"
    prefs = ctx.get("preferences") or {}
    tone = str(prefs.get("tone") or "friendly")
    problems = ctx.get("problems") or []

    akuntan_meta = next(
        (a for a in ctx.get("agents", []) if a.get("code") == "akuntan_agent"),
        None,
    )
    if akuntan_meta and not akuntan_meta.get("is_active", True):
        raise ValueError(
            "Agen Akuntan sedang dinonaktifkan. Aktifkan Agen Akuntan di Katalog Agent untuk membuat laporan harian."
        )

    local_today = datetime.now(resolve_business_tz(tz_name)).date().isoformat()
    effective_date = date_label or local_today

    txns = await asyncio.to_thread(repo.get_recent_transactions, business_id, 30)
    products = await asyncio.to_thread(repo.get_products, business_id)
    stats = _format_transactions_summary(txns)

    low_stock_items = [
        p
        for p in products
        if p.get("is_low_stock")
        or float(p.get("stock_qty") or 0) <= float(p.get("min_stock") or 0)
    ]

    settings = get_settings()
    has_llm_key = bool(
        settings.gemini_api_key
        and settings.gemini_api_key != "your_gemini_api_key_here"
    )

    if has_llm_key:
        try:
            products_txt = _format_products_for_prompt(products)
            problems_txt = format_business_problems_text(problems) or "(Belum disetel)"
            llm = get_chat_model(temperature=0.2)
            resp = await llm.ainvoke(
                [
                    SystemMessage(
                        content=(
                            f"Kamu adalah Agen Akuntan & Analis UMKM '{biz_name}' dengan gaya bahasa "
                            f"{describe_agent_tone(tone)}. Buat Ringkasan Laporan Harian dalam format Markdown rapi "
                            "(Keuangan Hari Ini, Perbandingan 7 Hari, Kondisi Stok Kritis, dan 2 Aksi Besok) "
                            "berdasarkan angka nyata berikut tanpa mengarang data."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Tanggal Laporan: {effective_date}\n"
                            f"Prioritas Masalah Pemilik:\n{problems_txt}\n\n"
                            f"Keuangan Hari Ini: Masuk Rp{stats['income_today']:,.0f}, "
                            f"Keluar Rp{stats['expense_today']:,.0f}, Bersih Rp{stats['net_today']:,.0f}\n"
                            f"7 Hari Terakhir: Masuk Rp{stats['income_7d']:,.0f}, "
                            f"Keluar Rp{stats['expense_7d']:,.0f}, Bersih Rp{stats['net_7d']:,.0f}\n\n"
                            f"Produk & Stok:\n{products_txt}"
                        )
                    ),
                ]
            )
            report_body = extract_text_content(resp.content).strip()
        except Exception as exc:
            logger.warning("Fallback laporan harian deterministik karena LLM gagal: %s", exc)
            report_body = _build_deterministic_report_markdown(
                business_name=biz_name,
                date_str=effective_date,
                stats=stats,
                low_stock_items=low_stock_items,
                problems=problems,
            )
    else:
        report_body = _build_deterministic_report_markdown(
            business_name=biz_name,
            date_str=effective_date,
            stats=stats,
            low_stock_items=low_stock_items,
            problems=problems,
        )

    akuntan_id = akuntan_meta["id"] if akuntan_meta else None

    title = f"Laporan Harian Otomatis ({effective_date})"
    saved = await asyncio.to_thread(
        repo.save_generated_content,
        business_id,
        akuntan_id,
        None,
        "report",
        title,
        report_body,
    )

    await event_bus.emit(
        Event3D(
            run_id=f"daily_{uuid4().hex[:8]}",
            business_id=business_id,
            type="artifact.created",
            agent_code="akuntan_agent",
            agent_id=akuntan_id,
            room_node=akuntan_meta["room_node"] if akuntan_meta else "Room_Finance",
            state="done",
            message=f"Ringkasan {title} telah disimpan ke Arsip.",
            payload={"content_id": saved.get("id"), "type": "report"},
        ),
        repo=repo,
    )

    # Jika koneksi Bot WA pemilik aktif & token tersedia, kirimkan ringkasan ke WA pemilik
    wa_conn = ctx.get("whatsapp_connection")
    if (
        isinstance(wa_conn, dict)
        and wa_conn.get("status") == "connected"
        and wa_conn.get("phone_number")
        and (settings.wa_api_token or "").strip()
    ):
        try:
            await send_wa_text(
                str(wa_conn["phone_number"]),
                format_reply_for_whatsapp(report_body),
            )
        except Exception as exc:
            logger.warning("Gagal meneruskan laporan harian ke WhatsApp: %s", exc)

    return {
        "business_id": business_id,
        "title": title,
        "date": effective_date,
        "content": saved,
        "metrics": {
            "income_today": stats["income_today"],
            "expense_today": stats["expense_today"],
            "net_today": stats["net_today"],
            "low_stock_count": len(low_stock_items),
        },
    }


async def process_due_daily_reports(repo: BusinessRepository) -> list[dict[str, Any]]:
    """Mengecek seluruh jadwal laporan aktif dan mengeksekusi yang sudah waktunya hari ini."""
    schedules = await asyncio.to_thread(repo.list_active_report_schedules)
    triggered: list[dict[str, Any]] = []
    now_utc = datetime.now(timezone.utc)

    for row in schedules:
        biz_id = str(row.get("business_id") or "")
        send_time = str(row.get("send_time") or "")[:5]
        if not biz_id or len(send_time) < 5:
            continue

        biz_meta = row.get("businesses")
        tz_name = (
            biz_meta.get("timezone")
            if isinstance(biz_meta, dict) and biz_meta.get("timezone")
            else "Asia/Jakarta"
        )
        local_now = now_utc.astimezone(resolve_business_tz(tz_name))

        local_date = local_now.date().isoformat()
        local_hhmm = local_now.strftime("%H:%M")
        if local_hhmm < send_time:
            continue

        title_prefix = f"Laporan Harian Otomatis ({local_date})"
        already_sent = await asyncio.to_thread(
            repo.has_daily_report_with_title_prefix, biz_id, title_prefix
        )
        if already_sent:
            continue

        try:
            result = await generate_and_archive_daily_report(
                biz_id, repo, date_label=local_date
            )
            triggered.append(result)
        except ValueError as exc:
            logger.info("Melewati jadwal laporan harian bisnis %s: %s", biz_id, exc)
            continue

    return triggered


async def run_daily_report_scheduler(stop_event: asyncio.Event) -> None:
    """Loop latar belakang yang mengecek report_schedules setiap 60 detik."""
    while not stop_event.is_set():
        try:
            settings = get_settings()
            if settings.effective_supabase_secret_key:
                repo = BusinessRepository(get_supabase_client())
                await process_due_daily_reports(repo)
        except Exception as exc:
            logger.debug("Scheduler laporan harian melewati siklus: %s", exc)

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=60.0)
        except TimeoutError:
            continue
