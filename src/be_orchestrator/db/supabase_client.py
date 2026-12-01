from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from supabase import Client, create_client

from be_orchestrator.config import get_settings
from be_orchestrator.schemas import DbAgentState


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


class BusinessRepository:
    """Repository terpusat yang memetakan skema THREEPROJECTKM di Supabase."""

    def __init__(self, client: Client):
        self.db = client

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
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if autonomy_mode is not None:
            updates["autonomy_mode"] = autonomy_mode
        if tone is not None:
            updates["tone"] = tone
        if not updates:
            return {}
        res = (
            self.db.table("agent_preferences")
            .update(updates)
            .eq("business_id", business_id)
            .execute()
        )
        return res.data[0] if res.data else updates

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
            for item in items:
                p_name = str(item.get("product_name", "")).strip().lower()
                qty = float(item.get("quantity", 0))
                u_price = float(item.get("unit_price", 0))
                if not p_name or qty <= 0:
                    continue
                matched = next(
                    (
                        p
                        for p in products
                        if p_name == p["name"].lower()
                        or p_name in p["name"].lower()
                        or p["name"].lower() in p_name
                    ),
                    None,
                )
                if matched:
                    cur_stock = matched.get("stock_qty")
                    # Hindari error CHECK constraint stock_qty >= 0 pada trigger trg_items_adjust_stock
                    if cur_stock is None or float(cur_stock) >= qty:
                        self.db.table("transaction_items").insert(
                            {
                                "transaction_id": txn["id"],
                                "product_id": matched["id"],
                                "quantity": qty,
                                "unit_price": u_price if u_price > 0 else float(matched["price"]),
                            }
                        ).execute()
                        matched_items.append(
                            {
                                "product_id": matched["id"],
                                "product_name": matched["name"],
                                "quantity": qty,
                            }
                        )

        return {"transaction": txn, "matched_stock_items": matched_items}

    def apply_restock(
        self, business_id: str, restock_items: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        products = self.get_products(business_id)
        updated: list[dict[str, Any]] = []
        for item in restock_items:
            p_name = str(item.get("product_name", "")).strip().lower()
            add_qty = float(item.get("suggested_order_qty", 0))
            if add_qty <= 0:
                continue
            matched = next(
                (
                    p
                    for p in products
                    if p_name == p["name"].lower()
                    or p_name in p["name"].lower()
                    or p["name"].lower() in p_name
                ),
                None,
            )
            if matched and matched.get("stock_qty") is not None:
                new_qty = float(matched["stock_qty"]) + add_qty
                self.db.table("products").update({"stock_qty": new_qty}).eq(
                    "id", matched["id"]
                ).execute()
                updated.append(
                    {
                        "product_id": matched["id"],
                        "product_name": matched["name"],
                        "old_stock": float(matched["stock_qty"]),
                        "new_stock": new_qty,
                    }
                )
        return updated

    def save_generated_content(
        self,
        business_id: str,
        agent_id: int | None,
        task_id: str | None,
        content_type: str,
        title: str,
        body: str,
    ) -> dict[str, Any]:
        res = (
            self.db.table("generated_content")
            .insert(
                {
                    "business_id": business_id,
                    "agent_id": agent_id,
                    "task_id": task_id,
                    "type": content_type,
                    "title": title,
                    "body": body,
                }
            )
            .execute()
        )
        return res.data[0]
