from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
import logging
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from supabase import Client, create_client

from be_orchestrator.config import get_settings
from be_orchestrator.schemas import DbAgentState

logger = logging.getLogger(__name__)


class SupabaseConfigError(RuntimeError):
    """Raised when Supabase credentials are missing or insufficient for RLS."""


def get_supabase_client(user_jwt: str | None = None) -> Client:
    """
    Membuat Supabase client.
    - Prioritas 1: SUPABASE_SERVICE_ROLE_KEY (server-side orchestrator penuh).
    - Prioritas 2: SUPABASE_PUBLISHABLE_KEY + user Bearer JWT (mengikuti RLS user).
    """
    settings = get_settings()
    if not settings.supabase_url:
        raise SupabaseConfigError("SUPABASE_URL belum dikonfigurasi di .env")

    secret_key = settings.effective_supabase_secret_key
    if secret_key:
        return create_client(settings.supabase_url, secret_key)

    if user_jwt and settings.supabase_publishable_key:
        client = create_client(settings.supabase_url, settings.supabase_publishable_key)
        client.postgrest.auth(user_jwt)
        return client

    raise SupabaseConfigError(
        "SUPABASE_SECRET_KEY / SUPABASE_SERVICE_ROLE_KEY belum diisi di .env (dan tidak ada header Authorization Bearer JWT). "
        "Isi SUPABASE_SECRET_KEY di file .env agar orchestrator dapat mengakses tabel bisnis."
    )


VALID_GOODS_UNITS = {
    "pcs",
    "cup",
    "porsi",
    "bungkus",
    "pack",
    "pouch",
    "botol",
    "kotak",
    "box",
    "lusin",
    "gram",
    "kg",
    "liter",
    "ml",
    "meter",
    "roll",
    "paket",
}

UNIT_SYNONYMS: dict[str, str] = {
    "biji": "pcs",
    "buah": "pcs",
    "butir": "pcs",
    "potong": "pcs",
    "unit": "pcs",
    "item": "pcs",
    "gelas": "cup",
    "piring": "porsi",
    "mangkok": "porsi",
    "mangkuk": "porsi",
    "sachet": "bungkus",
    "kantong": "bungkus",
    "kardus": "box",
    "dus": "box",
    "gr": "gram",
    "g": "gram",
    "kilogram": "kg",
    "kilo": "kg",
    "l": "liter",
    "ltr": "liter",
    "mililiter": "ml",
    "cc": "ml",
}


def normalize_goods_unit(raw_unit: str | None) -> str:
    if not raw_unit:
        return "pcs"
    cleaned = raw_unit.strip().lower()
    if cleaned in VALID_GOODS_UNITS:
        return cleaned
    return UNIT_SYNONYMS.get(cleaned, "pcs")


def generate_auto_sku(name: str, existing_skus: list[str]) -> str:
    """Generate SKU code matching frontend ProductDrawer (e.g. 'Es Matcha' -> 'EMA-001')."""
    cleaned = re.sub(r"[^A-Z0-9\s]", " ", (name or "").upper()).strip()
    words = [w for w in cleaned.split() if w]
    prefix = ""
    if len(words) >= 3:
        prefix = f"{words[0][0]}{words[1][0]}{words[2][0]}"
    elif len(words) == 2:
        prefix = f"{words[0][0]}{words[1][:2]}"
    elif len(words) == 1:
        prefix = words[0][:3]
    prefix = prefix.ljust(3, "X")[:3]

    used = {str(s).strip().upper() for s in existing_skus if s}
    for idx in range(1, 1000):
        candidate = f"{prefix}-{idx:03d}"
        if candidate not in used:
            return candidate
    return f"{prefix}-{int(datetime.now(timezone.utc).timestamp()) % 10000:04d}"


class BusinessRepository:
    """Repository terpusat yang memetakan skema THREEPROJECTKM di Supabase."""

    def __init__(self, client: Client, authenticated_user_id: str | None = None):
        self.db = client
        self.authenticated_user_id = authenticated_user_id

    def resolve_business_id(self, requested_business_id: str | None = None) -> str:
        """
        Menyelaraskan business_id dengan akun yang sedang login (owner_id == authenticated_user_id).
        Jika request memiliki Bearer JWT user yang valid, selalu pastikan bisnis milik user tersebut
        (urutan created_at terbaru sama dengan frontend).
        """
        clean_req = (requested_business_id or "").strip()
        if self.authenticated_user_id:
            owned_res = (
                self.db.table("businesses")
                .select("id, name, created_at")
                .eq("owner_id", self.authenticated_user_id)
                .order("created_at", desc=True)
                .execute()
            )
            owned = owned_res.data or []
            if owned:
                owned_ids = {row["id"] for row in owned}
                if clean_req and clean_req in owned_ids:
                    return clean_req
                return str(owned[0]["id"])

            created_res = (
                self.db.table("businesses")
                .insert(
                    {
                        "owner_id": self.authenticated_user_id,
                        "name": "Usaha Saya",
                        "template_id": 1,
                        "timezone": "Asia/Jakarta",
                        "onboarding_completed_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                .select("id")
                .single()
                .execute()
            )
            if created_res.data:
                return str(created_res.data["id"])

        if clean_req:
            return clean_req
        raise ValueError("business_id tidak ditemukan untuk sesi ini.")

    # ------------------------------------------------------------------
    # Business, Preferences & Catalog Agents
    # ------------------------------------------------------------------
    def list_businesses(self) -> list[dict[str, Any]]:
        res = (
            self.db.table("businesses")
            .select("id, name, description, city, timezone, agent_preferences(autonomy_mode, tone)")
            .order("created_at")
            .execute()
        )
        return res.data or []

    def get_business_context(self, business_id: str) -> dict[str, Any]:
        biz_res = (
            self.db.table("businesses")
            .select("id, name, description, address, city, phone, timezone")
            .eq("id", business_id)
            .limit(1)
            .execute()
        )
        if not biz_res.data:
            raise ValueError(f"Business dengan ID '{business_id}' tidak ditemukan atau tidak memiliki akses.")
        business = biz_res.data[0]

        pref_res = (
            self.db.table("agent_preferences")
            .select("autonomy_mode, tone, work_start, work_end")
            .eq("business_id", business_id)
            .limit(1)
            .execute()
        )
        preferences = pref_res.data[0] if pref_res.data else {
            "autonomy_mode": "ask_first",
            "tone": "friendly",
        }

        # Ambil semua katalog agent beserta status aktif & live status 3D-nya
        agents_res = (
            self.db.table("agents")
            .select(
                "id, code, name, description, is_available, room_node, "
                "character_color, character_accessory, sort_order, "
                "agent_categories(id, code, name)"
            )
            .order("sort_order")
            .execute()
        )
        ba_res = (
            self.db.table("business_agents")
            .select("agent_id, is_active")
            .eq("business_id", business_id)
            .execute()
        )
        # Auto-seed business_agents & agent_live_status untuk bisnis baru yang belum punya baris
        if agents_res.data and not ba_res.data:
            seed_ba = [
                {
                    "business_id": business_id,
                    "agent_id": ag["id"],
                    "is_active": True,
                }
                for ag in agents_res.data
                if ag.get("is_available")
            ]
            if seed_ba:
                self.db.table("business_agents").upsert(
                    seed_ba, on_conflict="business_id,agent_id"
                ).execute()
                seed_live = [
                    {
                        "business_id": business_id,
                        "agent_id": row["agent_id"],
                        "state": "idle",
                        "status_text": "Siap menerima tugas",
                    }
                    for row in seed_ba
                ]
                self.db.table("agent_live_status").upsert(
                    seed_live, on_conflict="business_id,agent_id"
                ).execute()
                ba_res = (
                    self.db.table("business_agents")
                    .select("agent_id, is_active")
                    .eq("business_id", business_id)
                    .execute()
                )

        live_res = (
            self.db.table("agent_live_status")
            .select("agent_id, state, status_text, current_task_id, updated_at")
            .eq("business_id", business_id)
            .execute()
        )

        active_map = {row["agent_id"]: row["is_active"] for row in (ba_res.data or [])}
        live_map = {row["agent_id"]: row for row in (live_res.data or [])}

        catalog: list[dict[str, Any]] = []
        for ag in agents_res.data or []:
            ag_id = ag["id"]
            live_info = live_map.get(ag_id, {})
            catalog.append(
                {
                    **ag,
                    "is_active": active_map.get(ag_id, False),
                    "live_state": live_info.get("state", "idle"),
                    "status_text": live_info.get("status_text"),
                    "current_task_id": live_info.get("current_task_id"),
                }
            )

        return {
            "business": business,
            "preferences": preferences,
            "problems": self.get_business_problems(business_id),
            "whatsapp_connection": self.get_whatsapp_connection(business_id),
            "report_schedule": self.get_report_schedule(business_id),
            "agents": catalog,
            "active_agents": [a for a in catalog if a["is_active"] and a["is_available"]],
        }

    def toggle_business_agent(
        self, business_id: str, agent_code: str, is_active: bool
    ) -> dict[str, Any]:
        ag_res = (
            self.db.table("agents")
            .select("id, code, name, room_node")
            .eq("code", agent_code)
            .limit(1)
            .execute()
        )
        if not ag_res.data:
            raise ValueError(f"Agent '{agent_code}' tidak ditemukan di katalog.")
        agent = ag_res.data[0]

        self.db.table("business_agents").upsert(
            {
                "business_id": business_id,
                "agent_id": agent["id"],
                "is_active": is_active,
            },
            on_conflict="business_id,agent_id",
        ).execute()

        self.db.table("agent_live_status").upsert(
            {
                "business_id": business_id,
                "agent_id": agent["id"],
                "state": "idle" if is_active else "resting",
                "status_text": "Siap menerima tugas" if is_active else "Nonaktif",
            },
            on_conflict="business_id,agent_id",
        ).execute()

        return {**agent, "is_active": is_active}

    def update_preferences(
        self,
        business_id: str,
        autonomy_mode: str | None = None,
        tone: str | None = None,
        work_start: str | None = None,
        work_end: str | None = None,
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if autonomy_mode is not None:
            updates["autonomy_mode"] = autonomy_mode
        if tone is not None:
            updates["tone"] = tone
        if work_start is not None:
            updates["work_start"] = work_start
        if work_end is not None:
            updates["work_end"] = work_end
        if not updates:
            return {}
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        existing = (
            self.db.table("agent_preferences")
            .select("business_id")
            .eq("business_id", business_id)
            .limit(1)
            .execute()
        )
        if existing.data:
            res = (
                self.db.table("agent_preferences")
                .update(updates)
                .eq("business_id", business_id)
                .execute()
            )
            return res.data[0] if res.data else updates

        payload = {
            "business_id": business_id,
            "autonomy_mode": autonomy_mode or "ask_first",
            "tone": tone or "friendly",
            "work_start": work_start or "08:00",
            "work_end": work_end or "17:00",
            "updated_at": updates["updated_at"],
        }
        res = (
            self.db.table("agent_preferences")
            .upsert(payload, on_conflict="business_id")
            .execute()
        )
        return res.data[0] if res.data else payload

    def get_business_problems(self, business_id: str) -> list[dict[str, Any]]:
        opts_res = (
            self.db.table("problem_options")
            .select("id, code, label, sort_order")
            .order("sort_order")
            .execute()
        )
        opt_map = {row["id"]: row for row in (opts_res.data or [])}
        bp_res = (
            self.db.table("business_problems")
            .select("problem_id, note")
            .eq("business_id", business_id)
            .execute()
        )
        items: list[dict[str, Any]] = []
        for row in bp_res.data or []:
            meta = opt_map.get(row["problem_id"])
            if not meta:
                continue
            items.append(
                {
                    "problem_id": row["problem_id"],
                    "code": meta["code"],
                    "label": meta["label"],
                    "note": row.get("note"),
                }
            )
        return items

    def update_business_problems(
        self,
        business_id: str,
        problem_codes: list[str],
        other_note: str | None = None,
    ) -> list[dict[str, Any]]:
        clean_codes = [c.strip() for c in problem_codes if c and c.strip()]
        if not clean_codes:
            raise ValueError("Pilih minimal satu prioritas masalah utama usaha.")
        if "other" in clean_codes and not (other_note or "").strip():
            raise ValueError("Jelaskan masalah lainnya terlebih dahulu pada kolom catatan.")

        opts_res = (
            self.db.table("problem_options")
            .select("id, code, label, sort_order")
            .order("sort_order")
            .execute()
        )
        code_to_opt = {row["code"]: row for row in (opts_res.data or [])}
        rows_to_insert: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for code in clean_codes:
            opt = code_to_opt.get(code)
            if not opt or opt["id"] in seen_ids:
                continue
            seen_ids.add(opt["id"])
            rows_to_insert.append(
                {
                    "business_id": business_id,
                    "problem_id": opt["id"],
                    "note": (other_note.strip() or None) if (code == "other" and other_note) else None,
                }
            )

        if not rows_to_insert:
            raise ValueError("Tidak ada kode masalah usaha yang valid.")

        self.db.table("business_problems").delete().eq("business_id", business_id).execute()
        self.db.table("business_problems").insert(rows_to_insert).execute()
        return self.get_business_problems(business_id)

    def get_settings_bundle(self, business_id: str) -> dict[str, Any]:
        ctx = self.get_business_context(business_id)
        opts_res = (
            self.db.table("problem_options")
            .select("id, code, label, sort_order")
            .order("sort_order")
            .execute()
        )
        settings = get_settings()
        akuntan_meta = next(
            (a for a in ctx.get("agents", []) if a.get("code") == "akuntan_agent"),
            None,
        )
        return {
            "business_id": business_id,
            "timezone": ctx["business"].get("timezone") or "Asia/Jakarta",
            "preferences": ctx["preferences"],
            "report_schedule": ctx["report_schedule"],
            "whatsapp_connection": ctx["whatsapp_connection"],
            "wa_configured": bool((settings.wa_api_token or "").strip()),
            "akuntan_active": bool(akuntan_meta.get("is_active", True)) if akuntan_meta else True,
            "problems": ctx["problems"],
            "problem_options": opts_res.data or [],
        }

    def list_active_report_schedules(self) -> list[dict[str, Any]]:
        res = (
            self.db.table("report_schedules")
            .select("id, business_id, is_active, send_time, businesses(id, name, timezone)")
            .eq("is_active", True)
            .execute()
        )
        return res.data or []

    def get_report_schedule(self, business_id: str) -> dict[str, Any] | None:
        res = (
            self.db.table("report_schedules")
            .select("id, business_id, is_active, send_time")
            .eq("business_id", business_id)
            .limit(1)
            .execute()
        )
        return res.data[0] if res.data else None

    def upsert_report_schedule(
        self,
        business_id: str,
        is_active: bool,
        send_time: str | None = None,
    ) -> dict[str, Any]:
        existing = self.get_report_schedule(business_id)
        resolved_time = send_time or (existing.get("send_time") if existing else None) or "20:00"
        if existing:
            res = (
                self.db.table("report_schedules")
                .update({"is_active": is_active, "send_time": resolved_time})
                .eq("id", existing["id"])
                .execute()
            )
            return res.data[0] if res.data else {"is_active": is_active, "send_time": resolved_time}
        res = (
            self.db.table("report_schedules")
            .insert({"business_id": business_id, "is_active": is_active, "send_time": resolved_time})
            .execute()
        )
        return res.data[0] if res.data else {"is_active": is_active, "send_time": resolved_time}

    # ------------------------------------------------------------------
    # Centralized WhatsApp Bot Connections
    # ------------------------------------------------------------------
    def get_whatsapp_connection(self, business_id: str) -> dict[str, Any] | None:
        res = (
            self.db.table("whatsapp_connections")
            .select("business_id, phone_number, provider, status, connected_at, last_checked_at, updated_at")
            .eq("business_id", business_id)
            .limit(1)
            .execute()
        )
        return res.data[0] if res.data else None

    def upsert_whatsapp_connection(
        self,
        business_id: str,
        phone_number: str,
        provider: str = "fonnte",
        status: str = "pending",
    ) -> dict[str, Any]:
        # Guard: 1 active phone_number can only belong to 1 connected business
        conflict = (
            self.db.table("whatsapp_connections")
            .select("business_id, status")
            .eq("phone_number", phone_number)
            .neq("business_id", business_id)
            .in_("status", ["connected", "pending"])
            .limit(1)
            .execute()
        )
        if conflict.data:
            raise ValueError(
                f"Nomor WhatsApp {phone_number} sudah terhubung ke bisnis lain."
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        allowed_db_provider = provider if provider in {"fonnte", "meta_cloud", "twilio"} else "fonnte"
        payload: dict[str, Any] = {
            "business_id": business_id,
            "phone_number": phone_number,
            "provider": allowed_db_provider,
            "status": status,
            "last_checked_at": now_iso,
            "updated_at": now_iso,
        }
        if status == "connected":
            payload["connected_at"] = now_iso

        res = (
            self.db.table("whatsapp_connections")
            .upsert(payload, on_conflict="business_id")
            .execute()
        )
        return res.data[0] if res.data else payload

    def get_business_by_wa_phone(self, phone_number: str) -> dict[str, Any] | None:
        candidates = [phone_number]
        if phone_number.startswith("62") and len(phone_number) > 4:
            candidates.append("0" + phone_number[2:])
        elif phone_number.startswith("0") and len(phone_number) > 3:
            candidates.append("62" + phone_number[1:])

        conn_res = (
            self.db.table("whatsapp_connections")
            .select("business_id, phone_number, provider, status")
            .in_("phone_number", candidates)
            .in_("status", ["connected", "pending"])
            .limit(1)
            .execute()
        )
        if not conn_res.data:
            return None
        conn = conn_res.data[0]
        biz_res = (
            self.db.table("businesses")
            .select("id, name, phone, city")
            .eq("id", conn["business_id"])
            .limit(1)
            .execute()
        )
        if not biz_res.data:
            return None
        return {**conn, "business": biz_res.data[0]}

    def disconnect_whatsapp(self, business_id: str) -> dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        res = (
            self.db.table("whatsapp_connections")
            .update({"status": "disconnected", "updated_at": now_iso})
            .eq("business_id", business_id)
            .execute()
        )
        return res.data[0] if res.data else {"business_id": business_id, "status": "disconnected"}

    def get_or_create_whatsapp_session(self, business_id: str) -> str:
        cutoff_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
        existing = (
            self.db.table("chat_sessions")
            .select("id, created_at")
            .eq("business_id", business_id)
            .eq("channel", "whatsapp")
            .gte("created_at", cutoff_24h)
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if existing.data:
            return existing.data[0]["id"]
        wib_now = datetime.now(timezone(timedelta(hours=7)))
        session_title = f"WhatsApp · {wib_now.strftime('%d %b %Y')}"
        return self.ensure_chat_session(
            business_id, None, "whatsapp", session_title
        )

    # ------------------------------------------------------------------
    # Live 3D Status & Agent Tasks (terhubung ke Supabase Realtime!)
    # ------------------------------------------------------------------
    def update_agent_live_status(
        self,
        business_id: str,
        agent_id: int,
        state: DbAgentState,
        status_text: str | None = None,
        current_task_id: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "business_id": business_id,
            "agent_id": agent_id,
            "state": state,
            "status_text": status_text,
            "current_task_id": current_task_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.db.table("agent_live_status").upsert(
            payload, on_conflict="business_id,agent_id"
        ).execute()

    def reset_all_agents_idle(self, business_id: str) -> int:
        res = (
            self.db.table("agent_live_status")
            .update(
                {
                    "state": "idle",
                    "status_text": "Siap menerima tugas",
                    "current_task_id": None,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            .eq("business_id", business_id)
            .execute()
        )
        return len(res.data or [])

    def create_agent_task(
        self,
        business_id: str,
        agent_id: int,
        action: str,
        title: str,
        payload: dict[str, Any],
        status: str = "in_progress",
        requires_approval: bool = False,
        origin_message_id: int | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        row: dict[str, Any] = {
            "business_id": business_id,
            "agent_id": agent_id,
            "origin_message_id": origin_message_id,
            "action": action,
            "title": title,
            "payload": payload,
            "status": status,
            "requires_approval": requires_approval,
            "started_at": now if status == "in_progress" else None,
        }
        res = self.db.table("agent_tasks").insert(row).execute()
        return res.data[0]

    def update_agent_task(
        self,
        task_id: str,
        status: str,
        result_summary: str | None = None,
        error_message: str | None = None,
        payload: dict[str, Any] | None = None,
        decided: bool = False,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        updates: dict[str, Any] = {
            "status": status,
            "updated_at": now,
        }
        if status == "awaiting_approval":
            updates["requires_approval"] = True
        if result_summary is not None:
            updates["result_summary"] = result_summary
        if error_message is not None:
            updates["error_message"] = error_message
        if payload is not None:
            updates["payload"] = payload
        if decided:
            updates["decided_at"] = now
        if status in ("completed", "failed", "rejected"):
            updates["completed_at"] = now
        res = self.db.table("agent_tasks").update(updates).eq("id", task_id).execute()
        return res.data[0] if res.data else {}

    def _attach_agent_metadata(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return rows
        ag_res = (
            self.db.table("agents")
            .select("id, code, name, room_node")
            .execute()
        )
        ag_map = {a["id"]: a for a in (ag_res.data or [])}
        for r in rows:
            r["agents"] = ag_map.get(r.get("agent_id"), {})
        return rows

    def get_agent_task(self, task_id: str) -> dict[str, Any] | None:
        res = (
            self.db.table("agent_tasks")
            .select("*")
            .eq("id", task_id)
            .limit(1)
            .execute()
        )
        rows = self._attach_agent_metadata(res.data or [])
        return rows[0] if rows else None

    def list_business_tasks(
        self, business_id: str, status: str | None = None, limit: int = 30
    ) -> list[dict[str, Any]]:
        q = (
            self.db.table("agent_tasks")
            .select("*")
            .eq("business_id", business_id)
            .order("created_at", desc=True)
            .limit(limit)
        )
        if status:
            q = q.eq("status", status)
        res = q.execute()
        return self._attach_agent_metadata(res.data or [])

    # ------------------------------------------------------------------
    # Chat Sessions & Messages
    # ------------------------------------------------------------------
    def ensure_chat_session(
        self,
        business_id: str,
        session_id: str | None = None,
        channel: str = "web",
        title: str | None = None,
    ) -> str:
        if session_id:
            chk = (
                self.db.table("chat_sessions")
                .select("id")
                .eq("id", session_id)
                .eq("business_id", business_id)
                .limit(1)
                .execute()
            )
            if chk.data:
                return session_id

        res = (
            self.db.table("chat_sessions")
            .insert(
                {
                    "business_id": business_id,
                    "channel": channel,
                    "title": (title or "Percakapan Orchestrator")[:80],
                }
            )
            .execute()
        )
        return res.data[0]["id"]

    def add_chat_message(
        self,
        session_id: str,
        role: str,
        content: str,
        agent_id: int | None = None,
    ) -> dict[str, Any]:
        res = (
            self.db.table("chat_messages")
            .insert(
                {
                    "session_id": session_id,
                    "role": role,
                    "content": content,
                    "agent_id": agent_id,
                }
            )
            .execute()
        )
        return res.data[0]

    def get_recent_chat_messages(
        self,
        session_id: str,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        res = (
            self.db.table("chat_messages")
            .select("id, role, content, created_at")
            .eq("session_id", session_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        rows = list(res.data or [])
        rows.reverse()
        return rows

    # ------------------------------------------------------------------
    # Business Data: Products, Transactions, Generated Content
    # ------------------------------------------------------------------
    def get_products(self, business_id: str) -> list[dict[str, Any]]:
        res = (
            self.db.table("products")
            .select(
                "id, name, sku, item_type, unit, price, cost_price, "
                "stock_qty, min_stock, is_low_stock"
            )
            .eq("business_id", business_id)
            .is_("deleted_at", "null")
            .order("name")
            .execute()
        )
        return res.data or []

    def get_recent_transactions(
        self, business_id: str, days: int = 30
    ) -> list[dict[str, Any]]:
        since = (date.today() - timedelta(days=days)).isoformat()
        res = (
            self.db.table("transactions")
            .select(
                "id, type, amount, description, transaction_date, created_at, "
                "transaction_categories(name)"
            )
            .eq("business_id", business_id)
            .gte("transaction_date", since)
            .order("transaction_date", desc=True)
            .limit(100)
            .execute()
        )
        return res.data or []

    def resolve_category_id(
        self, business_id: str, txn_type: str, category_name: str | None
    ) -> int | None:
        res = (
            self.db.table("transaction_categories")
            .select("id, business_id, type, name")
            .eq("type", txn_type)
            .execute()
        )
        rows = [
            r
            for r in (res.data or [])
            if r["business_id"] in (None, business_id)
        ]
        if not rows:
            return None
        if category_name:
            target = category_name.strip().lower()
            for r in rows:
                if r["name"].strip().lower() == target:
                    return r["id"]
            for r in rows:
                if target in r["name"].strip().lower() or r["name"].strip().lower() in target:
                    return r["id"]
        return rows[0]["id"]

    def record_transaction(
        self,
        business_id: str,
        txn_type: str,
        amount: float,
        description: str,
        category_name: str | None = None,
        transaction_date: str | None = None,
        task_id: str | None = None,
        items: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        cat_id = self.resolve_category_id(business_id, txn_type, category_name)
        txn_date = transaction_date or date.today().isoformat()

        txn_res = (
            self.db.table("transactions")
            .insert(
                {
                    "business_id": business_id,
                    "type": txn_type,
                    "category_id": cat_id,
                    "amount": round(float(amount), 2),
                    "description": description,
                    "transaction_date": txn_date,
                    "task_id": task_id,
                }
            )
            .execute()
        )
        txn = txn_res.data[0]

        # Jika penjualan (income), petakan item ke produk untuk trigger pengurangan stok otomatis
        matched_items: list[dict[str, Any]] = []
        if txn_type == "income" and items:
            products = self.get_products(business_id)
            computed_total = 0.0
            for item in items:
                p_name = str(item.get("product_name", "")).strip().lower()
                qty = float(item.get("quantity", 0))
                u_price = float(item.get("unit_price", 0))
                if not p_name or qty <= 0:
                    continue
                matched = self._match_product(products, p_name)
                if matched:
                    cur_stock = matched.get("stock_qty")
                    resolved_price = u_price if u_price > 0 else float(matched.get("price") or 0)
                    computed_total += qty * resolved_price
                    # Hindari error CHECK constraint stock_qty >= 0 pada trigger trg_items_adjust_stock
                    if cur_stock is None or float(cur_stock) >= qty:
                        self.db.table("transaction_items").insert(
                            {
                                "transaction_id": txn["id"],
                                "product_id": matched["id"],
                                "quantity": qty,
                                "unit_price": resolved_price,
                            }
                        ).execute()
                        # Pastikan stok terpotong jika trigger DB belum mengurangi stock_qty
                        if cur_stock is not None:
                            chk = (
                                self.db.table("products")
                                .select("stock_qty")
                                .eq("id", matched["id"])
                                .limit(1)
                                .execute()
                            )
                            after_qty = (
                                float(chk.data[0]["stock_qty"])
                                if chk.data and chk.data[0].get("stock_qty") is not None
                                else float(cur_stock)
                            )
                            if abs(after_qty - float(cur_stock)) < 1e-6:
                                new_s = max(0.0, float(cur_stock) - qty)
                                self.db.table("products").update(
                                    {
                                        "stock_qty": new_s,
                                        "updated_at": datetime.now(timezone.utc).isoformat(),
                                    }
                                ).eq("id", matched["id"]).execute()
                                after_qty = new_s
                            matched["stock_qty"] = after_qty
                        matched_items.append(
                            {
                                "product_id": matched["id"],
                                "product_name": matched["name"],
                                "quantity": qty,
                                "remaining_stock": matched.get("stock_qty"),
                            }
                        )
            if float(amount or 0) <= 0 and computed_total > 0:
                self.db.table("transactions").update(
                    {"amount": round(computed_total, 2)}
                ).eq("id", txn["id"]).execute()
                txn["amount"] = round(computed_total, 2)

        return {"transaction": txn, "matched_stock_items": matched_items}

    @staticmethod
    def _match_product(
        products: list[dict[str, Any]], raw_name: str
    ) -> dict[str, Any] | None:
        target = raw_name.strip().lower()
        if not target:
            return products[0] if len(products) == 1 else None
        if target in {"barang", "produk", "stok", "menu", "item"} and len(products) == 1:
            return products[0]
        for p in products:
            if p["name"].strip().lower() == target:
                return p
        for p in products:
            pname = p["name"].strip().lower()
            if target in pname or pname in target:
                return p
        return None

    def _record_stock_movement(
        self,
        business_id: str,
        product_id: str | None,
        qty_before: float,
        qty_after: float,
        *,
        unit: str | None = None,
        task_id: str | None = None,
        note: str | None = None,
        is_initial: bool = False,
    ) -> None:
        if not product_id:
            return
        qty_change = round(float(qty_after) - float(qty_before), 4)
        if not is_initial and abs(qty_change) < 1e-6:
            return

        # Jika DB memiliki trigger products -> stock_movements (membuat baris source='manual', task_id=NULL),
        # perbarui baris trigger tersebut agar tidak duplikat sekaligus membawa source='ai_agent' & task_id.
        try:
            recent = (
                self.db.table("stock_movements")
                .select("id, source, task_id, qty_after, qty_change, created_at")
                .eq("business_id", business_id)
                .eq("product_id", product_id)
                .order("created_at", desc=True)
                .limit(1)
                .execute()
            )
            latest = recent.data[0] if recent.data else None
            if (
                latest
                and latest.get("task_id") is None
                and latest.get("source") in ("manual", "initial", "ai_agent", None)
                and abs(float(latest.get("qty_after") or 0.0) - float(qty_after)) < 1e-4
                and abs(float(latest.get("qty_change") or 0.0) - qty_change) < 1e-4
            ):
                created_raw = latest.get("created_at")
                is_recent = True
                if isinstance(created_raw, str):
                    try:
                        created_dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
                        is_recent = (datetime.now(timezone.utc) - created_dt).total_seconds() <= 15
                    except ValueError:
                        is_recent = True
                if is_recent:
                    upd_payload: dict[str, Any] = {"source": "ai_agent"}
                    if task_id:
                        upd_payload["task_id"] = task_id
                    if note:
                        upd_payload["note"] = note
                    (
                        self.db.table("stock_movements")
                        .update(upd_payload)
                        .eq("id", latest["id"])
                        .execute()
                    )
                    return
        except Exception as exc:
            logger.debug("Lewati pengecekan trigger stock_movements terbaru: %s", exc)

        movement_type = "initial" if is_initial else ("in" if qty_change >= 0 else "out")
        row: dict[str, Any] = {
            "business_id": business_id,
            "product_id": product_id,
            "movement_type": movement_type,
            "qty_before": round(float(qty_before), 4),
            "qty_change": qty_change,
            "qty_after": round(float(qty_after), 4),
            "source": "ai_agent",
            "task_id": task_id,
            "unit": unit,
            "note": note,
        }
        try:
            self.db.table("stock_movements").insert(row).execute()
        except Exception as exc:
            # Fallback jika CHECK constraint movement_type memakai 'adjustment'
            if movement_type != "adjustment":
                try:
                    self.db.table("stock_movements").insert(
                        {**row, "movement_type": "adjustment"}
                    ).execute()
                    return
                except Exception:
                    pass
            logger.warning("Gagal mencatat stock_movements untuk produk %s: %s", product_id, exc)

    def apply_stock_mutations(
        self,
        business_id: str,
        mutations: list[dict[str, Any]],
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Mengeksekusi perubahan langsung pada public.products (selaras dengan halaman Stok FE:
        item_type='goods', deleted_at=None, unit ternormalisasi, updated_at terbaru).
        """
        products = self.get_products(business_id)
        now_iso = datetime.now(timezone.utc).isoformat()
        created: list[dict[str, Any]] = []
        updated: list[dict[str, Any]] = []
        deleted: list[dict[str, Any]] = []
        skipped: list[str] = []

        for mut in mutations:
            action = str(mut.get("action") or "add_stock").strip()
            raw_name = str(mut.get("product_name") or "").strip()
            matched = self._match_product(products, raw_name)

            if action == "delete_product":
                if not matched:
                    skipped.append(f"Produk '{raw_name}' tidak ditemukan untuk dihapus.")
                    continue
                self.db.table("products").update(
                    {"deleted_at": now_iso, "updated_at": now_iso}
                ).eq("id", matched["id"]).eq("business_id", business_id).execute()
                products = [p for p in products if p["id"] != matched["id"]]
                deleted.append({"product_id": matched["id"], "product_name": matched["name"]})
                continue

            if action == "create_product":
                exact_existing = next(
                    (
                        p
                        for p in products
                        if p["name"].strip().lower() == raw_name.lower()
                    ),
                    None,
                )
                unit_val = normalize_goods_unit(mut.get("unit"))
                init_stock = (
                    max(0.0, float(mut["stock_qty"]))
                    if mut.get("stock_qty") is not None
                    else max(0.0, float(mut.get("quantity_delta") or 0.0))
                )
                min_s = (
                    max(0.0, float(mut["min_stock"]))
                    if mut.get("min_stock") is not None
                    else 5.0
                )
                sell_price = (
                    max(0.0, round(float(mut["price"]), 2))
                    if mut.get("price") is not None
                    else 0.0
                )
                cost_p = (
                    max(0.0, round(float(mut["cost_price"]), 2))
                    if mut.get("cost_price") is not None
                    else None
                )
                clean_title = raw_name or "Produk Baru"
                existing_skus = [str(p.get("sku") or "") for p in products]
                explicit_sku = str(mut["sku"]).strip() if mut.get("sku") else ""

                if exact_existing:
                    old_stock = float(exact_existing.get("stock_qty") or 0.0)
                    new_stock = (
                        init_stock
                        if mut.get("stock_qty") is not None
                        else old_stock + max(0.0, float(mut.get("quantity_delta") or 0.0))
                    )
                    upd_fields: dict[str, Any] = {
                        "item_type": "goods",
                        "stock_qty": new_stock,
                        "updated_at": now_iso,
                    }
                    if mut.get("price") is not None:
                        upd_fields["price"] = sell_price
                    if mut.get("cost_price") is not None:
                        upd_fields["cost_price"] = cost_p
                    if mut.get("min_stock") is not None:
                        upd_fields["min_stock"] = min_s
                    if mut.get("unit") is not None:
                        upd_fields["unit"] = unit_val
                    existing_sku = str(exact_existing.get("sku") or "").strip()
                    if explicit_sku:
                        upd_fields["sku"] = explicit_sku
                    elif not existing_sku:
                        upd_fields["sku"] = generate_auto_sku(
                            str(exact_existing.get("name") or clean_title), existing_skus
                        )
                    res = (
                        self.db.table("products")
                        .update(upd_fields)
                        .eq("id", exact_existing["id"])
                        .eq("business_id", business_id)
                        .execute()
                    )
                    row = res.data[0] if res.data else {**exact_existing, **upd_fields}
                    exact_existing.update(row)
                    updated.append(
                        {
                            "product_id": exact_existing["id"],
                            "product_name": exact_existing["name"],
                            "old_stock": old_stock,
                            "new_stock": new_stock,
                            "price": row.get("price"),
                            "min_stock": row.get("min_stock"),
                            "unit": row.get("unit") or unit_val,
                        }
                    )
                    self._record_stock_movement(
                        business_id,
                        exact_existing["id"],
                        old_stock,
                        new_stock,
                        unit=row.get("unit") or unit_val,
                        task_id=task_id,
                        note=mut.get("note") or f"Mutasi stok AI ({exact_existing['name']})",
                    )
                else:
                    clean_title = raw_name or "Produk Baru"
                    sku_val = explicit_sku or generate_auto_sku(clean_title, existing_skus)
                    ins_payload: dict[str, Any] = {
                        "business_id": business_id,
                        "item_type": "goods",
                        "name": clean_title,
                        "sku": sku_val,
                        "unit": unit_val,
                        "price": sell_price,
                        "cost_price": cost_p,
                        "stock_qty": init_stock,
                        "min_stock": min_s,
                        "updated_at": now_iso,
                    }
                    res = self.db.table("products").insert(ins_payload).execute()
                    new_row = res.data[0] if res.data else ins_payload
                    products.append(new_row)
                    created.append(
                        {
                            "product_id": new_row.get("id"),
                            "product_name": new_row.get("name", clean_title),
                            "stock_qty": init_stock,
                            "min_stock": min_s,
                            "price": sell_price,
                            "cost_price": cost_p,
                            "unit": unit_val,
                        }
                    )
                    self._record_stock_movement(
                        business_id,
                        new_row.get("id"),
                        0.0,
                        init_stock,
                        unit=unit_val,
                        task_id=task_id,
                        note=mut.get("note") or f"Produk baru via AI ({clean_title})",
                        is_initial=True,
                    )
                continue

            # add_stock / reduce_stock / update_product
            if not matched:
                # Jika user menyebut nama produk spesifik yang belum ada saat add_stock/update_product, buat produk baru otomatis
                if raw_name and raw_name.lower() not in {"barang", "produk", "stok", "menu", "item"} and action in {"add_stock", "update_product"}:
                    unit_val = normalize_goods_unit(mut.get("unit"))
                    init_qty = (
                        max(0.0, float(mut["stock_qty"]))
                        if mut.get("stock_qty") is not None
                        else max(0.0, float(mut.get("quantity_delta") or 0.0))
                    )
                    min_s = (
                        max(0.0, float(mut["min_stock"]))
                        if mut.get("min_stock") is not None
                        else 5.0
                    )
                    sell_price = (
                        max(0.0, round(float(mut["price"]), 2))
                        if mut.get("price") is not None
                        else 0.0
                    )
                    cost_p = (
                        max(0.0, round(float(mut["cost_price"]), 2))
                        if mut.get("cost_price") is not None
                        else None
                    )
                    existing_skus = [str(p.get("sku") or "") for p in products]
                    ins_payload = {
                        "business_id": business_id,
                        "item_type": "goods",
                        "name": raw_name,
                        "sku": (
                            str(mut["sku"]).strip()
                            if mut.get("sku")
                            else generate_auto_sku(raw_name, existing_skus)
                        ),
                        "unit": unit_val,
                        "price": sell_price,
                        "cost_price": cost_p,
                        "stock_qty": init_qty,
                        "min_stock": min_s,
                        "updated_at": now_iso,
                    }
                    res = self.db.table("products").insert(ins_payload).execute()
                    new_row = res.data[0] if res.data else ins_payload
                    products.append(new_row)
                    created.append(
                        {
                            "product_id": new_row.get("id"),
                            "product_name": new_row.get("name", raw_name),
                            "stock_qty": init_qty,
                            "min_stock": min_s,
                            "price": sell_price,
                            "cost_price": cost_p,
                            "unit": unit_val,
                        }
                    )
                    self._record_stock_movement(
                        business_id,
                        new_row.get("id"),
                        0.0,
                        init_qty,
                        unit=unit_val,
                        task_id=task_id,
                        note=mut.get("note") or f"Produk baru via AI ({raw_name})",
                        is_initial=True,
                    )
                else:
                    skipped.append(f"Produk '{raw_name or '(tanpa nama)'}' tidak ditemukan di daftar stok.")
                continue

            old_stock = float(matched.get("stock_qty") or 0.0)
            if action == "add_stock":
                delta = abs(
                    float(
                        mut["quantity_delta"]
                        if mut.get("quantity_delta") is not None
                        else (mut.get("stock_qty") or 0.0)
                    )
                )
                new_stock = old_stock + delta
            elif action == "reduce_stock":
                delta = abs(
                    float(
                        mut["quantity_delta"]
                        if mut.get("quantity_delta") is not None
                        else (mut.get("stock_qty") or 0.0)
                    )
                )
                new_stock = max(0.0, old_stock - delta)
            else:  # update_product
                if mut.get("stock_qty") is not None:
                    new_stock = max(0.0, float(mut["stock_qty"]))
                elif mut.get("quantity_delta") is not None:
                    new_stock = max(0.0, old_stock + float(mut["quantity_delta"]))
                else:
                    new_stock = old_stock

            upd_fields = {
                "item_type": "goods",
                "stock_qty": new_stock,
                "updated_at": now_iso,
            }
            if mut.get("new_name"):
                upd_fields["name"] = str(mut["new_name"]).strip()
            if mut.get("price") is not None:
                upd_fields["price"] = max(0.0, round(float(mut["price"]), 2))
            if mut.get("cost_price") is not None:
                upd_fields["cost_price"] = max(0.0, round(float(mut["cost_price"]), 2))
            if mut.get("min_stock") is not None:
                upd_fields["min_stock"] = max(0.0, float(mut["min_stock"]))
            if mut.get("unit") is not None:
                upd_fields["unit"] = normalize_goods_unit(mut.get("unit"))
            if mut.get("sku") is not None and str(mut["sku"]).strip():
                upd_fields["sku"] = str(mut["sku"]).strip()

            res = (
                self.db.table("products")
                .update(upd_fields)
                .eq("id", matched["id"])
                .eq("business_id", business_id)
                .execute()
            )
            row = res.data[0] if res.data else {**matched, **upd_fields}
            matched.update(row)
            updated.append(
                {
                    "product_id": matched["id"],
                    "product_name": matched["name"],
                    "old_stock": old_stock,
                    "new_stock": new_stock,
                    "price": matched.get("price"),
                    "min_stock": matched.get("min_stock"),
                    "unit": matched.get("unit") or "pcs",
                }
            )
            self._record_stock_movement(
                business_id,
                matched["id"],
                old_stock,
                new_stock,
                unit=matched.get("unit") or "pcs",
                task_id=task_id,
                note=mut.get("note") or f"Mutasi stok AI ({action})",
            )

        return {
            "created": created,
            "updated": updated,
            "deleted": deleted,
            "skipped": skipped,
        }

    def apply_restock(
        self,
        business_id: str,
        restock_items: list[dict[str, Any]],
        task_id: str | None = None,
    ) -> list[dict[str, Any]]:
        products = self.get_products(business_id)
        now_iso = datetime.now(timezone.utc).isoformat()
        updated: list[dict[str, Any]] = []
        for item in restock_items:
            raw_name = str(item.get("product_name", "")).strip()
            add_qty = float(item.get("suggested_order_qty", 0))
            if not raw_name or add_qty <= 0:
                continue
            matched = self._match_product(products, raw_name)
            if matched:
                old_qty = float(matched.get("stock_qty") or 0.0)
                new_qty = old_qty + add_qty
                self.db.table("products").update(
                    {
                        "item_type": "goods",
                        "stock_qty": new_qty,
                        "updated_at": now_iso,
                    }
                ).eq("id", matched["id"]).eq("business_id", business_id).execute()
                matched["stock_qty"] = new_qty
                updated.append(
                    {
                        "product_id": matched["id"],
                        "product_name": matched["name"],
                        "old_stock": old_qty,
                        "new_stock": new_qty,
                    }
                )
                self._record_stock_movement(
                    business_id,
                    matched["id"],
                    old_qty,
                    new_qty,
                    unit=matched.get("unit") or "pcs",
                    task_id=task_id,
                    note=f"Restock PO AI ({matched['name']})",
                )
            else:
                min_s = max(0.0, float(item.get("min_stock") or 5.0))
                unit_cost = float(item.get("estimated_unit_cost") or 0.0)
                ins = {
                    "business_id": business_id,
                    "item_type": "goods",
                    "name": raw_name,
                    "sku": item.get("sku"),
                    "unit": "pcs",
                    "price": unit_cost,
                    "cost_price": unit_cost if unit_cost > 0 else None,
                    "stock_qty": add_qty,
                    "min_stock": min_s,
                    "updated_at": now_iso,
                }
                res = self.db.table("products").insert(ins).execute()
                new_row = res.data[0] if res.data else ins
                products.append(new_row)
                updated.append(
                    {
                        "product_id": new_row.get("id"),
                        "product_name": new_row.get("name", raw_name),
                        "old_stock": 0.0,
                        "new_stock": add_qty,
                    }
                )
                self._record_stock_movement(
                    business_id,
                    new_row.get("id"),
                    0.0,
                    add_qty,
                    unit="pcs",
                    task_id=task_id,
                    note=f"Restock produk baru via AI ({raw_name})",
                    is_initial=True,
                )
        return updated

    def upload_poster_to_storage(
        self,
        business_id: str,
        file_path: Path,
        mime_type: str = "image/png",
        bucket_name: str = "archives",
    ) -> dict[str, Any] | None:
        """Unggah poster ke Supabase Storage & catat di tabel `files`."""
        if not file_path.is_file():
            return None
        raw_bytes = file_path.read_bytes()
        storage_path = f"{business_id}/{file_path.name}"
        try:
            storage = self.db.storage
            try:
                storage.get_bucket(bucket_name)
            except Exception:
                try:
                    storage.create_bucket(bucket_name, options={"public": True})
                except Exception:
                    pass

            storage.from_(bucket_name).upload(
                storage_path,
                raw_bytes,
                file_options={"content-type": mime_type, "upsert": "true"},
            )
            public_url = storage.from_(bucket_name).get_public_url(storage_path)
            file_res = (
                self.db.table("files")
                .insert(
                    {
                        "business_id": business_id,
                        "storage_path": storage_path,
                        "mime_type": mime_type,
                        "original_name": file_path.name,
                        "size_bytes": len(raw_bytes),
                    }
                )
                .execute()
            )
            file_id = file_res.data[0]["id"] if file_res.data else None
            return {
                "file_id": file_id,
                "public_url": public_url,
                "storage_path": storage_path,
            }
        except Exception as exc:
            logger.warning("Gagal unggah poster ke Supabase Storage (%s): %s", storage_path, exc)
            return None

    def save_generated_content(
        self,
        business_id: str,
        agent_id: int | None,
        task_id: str | None,
        content_type: str,
        title: str,
        body: str,
        file_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "business_id": business_id,
            "agent_id": agent_id,
            "task_id": task_id,
            "type": content_type,
            "title": title,
            "body": body,
        }
        if file_id:
            payload["file_id"] = file_id
        res = (
            self.db.table("generated_content")
            .insert(payload)
            .execute()
        )
        return res.data[0]

    # ------------------------------------------------------------------
    # Modul Arsip (F-30, F-31, F-32)
    # ------------------------------------------------------------------
    def _enrich_archive_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        agents_res = (
            self.db.table("agents")
            .select("id, code, name, character_color")
            .execute()
        )
        agent_map = {a["id"]: a for a in (agents_res.data or [])}

        file_ids = list({r["file_id"] for r in rows if r.get("file_id")})
        file_map: dict[str, dict[str, Any]] = {}
        if file_ids:
            files_res = (
                self.db.table("files")
                .select("id, storage_path, mime_type, original_name, size_bytes")
                .in_("id", file_ids)
                .execute()
            )
            file_map = {f["id"]: f for f in (files_res.data or [])}

        enriched: list[dict[str, Any]] = []
        for row in rows:
            ag_id = row.get("agent_id")
            f_id = row.get("file_id")
            enriched.append(
                {
                    **row,
                    "agent": agent_map.get(ag_id) if ag_id else None,
                    "file": file_map.get(f_id) if f_id else None,
                }
            )
        return enriched

    def list_generated_content(
        self,
        business_id: str,
        content_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        specific_date: str | None = None,
        search: str | None = None,
        sort_order: str = "newest",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        query = (
            self.db.table("generated_content")
            .select("id, business_id, agent_id, task_id, type, title, body, file_id, created_at")
            .eq("business_id", business_id)
        )
        if content_type and content_type != "all":
            query = query.eq("type", content_type)
        if specific_date:
            biz_res = (
                self.db.table("businesses")
                .select("timezone")
                .eq("id", business_id)
                .limit(1)
                .execute()
            )
            tz_name = (
                (biz_res.data[0].get("timezone") if biz_res.data else None)
                or "Asia/Jakarta"
            )
            try:
                tz = ZoneInfo(tz_name)
            except ZoneInfoNotFoundError:
                tz = timezone(timedelta(hours=7))
            local_start = datetime.fromisoformat(f"{specific_date}T00:00:00").replace(tzinfo=tz)
            local_end = local_start + timedelta(days=1) - timedelta(microseconds=1)
            start_utc = local_start.astimezone(timezone.utc).isoformat()
            end_utc = local_end.astimezone(timezone.utc).isoformat()
            query = query.gte("created_at", start_utc).lte("created_at", end_utc)
        else:
            if date_from:
                query = query.gte("created_at", date_from)
            if date_to:
                query = query.lte("created_at", date_to)

        ascending = sort_order == "oldest"
        res = query.order("created_at", desc=not ascending).execute()
        enriched = self._enrich_archive_rows(res.data or [])

        if search and search.strip():
            kw = search.strip().lower()
            enriched = [
                item
                for item in enriched
                if kw in (item.get("title") or "").lower()
                or kw in (item.get("body") or "").lower()
                or kw in ((item.get("agent") or {}).get("name") or "").lower()
            ]

        if sort_order == "title_asc":
            enriched.sort(key=lambda item: (item.get("title") or "").lower())

        total = len(enriched)
        paged = enriched[offset : offset + limit]
        return {"total": total, "items": paged}

    def get_generated_content_item(
        self, business_id: str, content_id: str
    ) -> dict[str, Any]:
        res = (
            self.db.table("generated_content")
            .select("id, business_id, agent_id, task_id, type, title, body, file_id, created_at")
            .eq("id", content_id)
            .eq("business_id", business_id)
            .limit(1)
            .execute()
        )
        if not res.data:
            raise ValueError(f"Item arsip '{content_id}' tidak ditemukan.")
        return self._enrich_archive_rows(res.data)[0]

    def delete_generated_content(
        self,
        business_id: str,
        content_id: str,
        assets_dir: Path = Path("generated_assets"),
    ) -> dict[str, Any]:
        item = self.get_generated_content_item(business_id, content_id)
        (
            self.db.table("generated_content")
            .delete()
            .eq("id", content_id)
            .eq("business_id", business_id)
            .execute()
        )

        asset_deleted = False
        file_meta = item.get("file") if isinstance(item.get("file"), dict) else None
        if file_meta and file_meta.get("storage_path"):
            try:
                self.db.storage.from_("archives").remove([str(file_meta["storage_path"])])
                asset_deleted = True
            except Exception as exc:
                logger.warning("Gagal menghapus objek Storage arsip: %s", exc)
        if item.get("file_id"):
            try:
                self.db.table("files").delete().eq("id", item["file_id"]).eq("business_id", business_id).execute()
            except Exception as exc:
                logger.warning("Gagal menghapus metadata tabel files: %s", exc)

        body = (item.get("body") or "").strip()
        if item.get("type") == "image" and body.startswith("/assets/"):
            rel_name = body[len("/assets/") :].split("?")[0].strip()
            if rel_name and "/" not in rel_name and "\\" not in rel_name:
                target_path = (assets_dir / rel_name).resolve()
                base_dir = assets_dir.resolve()
                if target_path.parent == base_dir and target_path.is_file():
                    target_path.unlink(missing_ok=True)
                    asset_deleted = True
                # Bersihkan pasangan *_wa.* bila ada
                stem = Path(rel_name).stem
                for wa_ext in ("jpg", "jpeg", "png"):
                    wa_path = (assets_dir / f"{stem}_wa.{wa_ext}").resolve()
                    if wa_path.parent == base_dir and wa_path.is_file():
                        wa_path.unlink(missing_ok=True)

        return {
            "deleted_id": content_id,
            "asset_deleted": asset_deleted,
        }

    def has_daily_report_with_title_prefix(
        self, business_id: str, title_prefix: str
    ) -> bool:
        res = (
            self.db.table("generated_content")
            .select("id")
            .eq("business_id", business_id)
            .eq("type", "report")
            .ilike("title", f"{title_prefix}%")
            .limit(1)
            .execute()
        )
        return bool(res.data)
