from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from be_orchestrator.agents.llm import generate_poster_asset
from be_orchestrator.api.deps import get_repo
from be_orchestrator.main import app
from be_orchestrator.schemas import (
    ExecutionPlan,
    ExtractedReceiptItem,
    GudangOutput,
    KasirExtraction,
    PenjadwalOutput,
    PlannedStep,
    RestockItemDraft,
    ScheduleEntryDraft,
    StockMutationItem,
)


class FakeBusinessRepo:
    def __init__(self, autonomy_mode: str = "ask_first", tone: str = "friendly") -> None:
        self.business_id = "dda7f77a-e926-47a8-ae30-18de86412633"
        self.authenticated_user_id: str | None = None
        self.autonomy_mode = autonomy_mode
        self.tone = tone
        self.tasks: dict[str, dict[str, Any]] = {}
        self.live_statuses: dict[int, dict[str, Any]] = {}
        self.transactions: list[dict[str, Any]] = []
        self.stock_movements: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []
        self.products: list[dict[str, Any]] = [
            {
                "id": "prod_1",
                "name": "Kopi Susu Gula Aren 250ml",
                "sku": "KS-001",
                "unit": "botol",
                "price": 22000,
                "cost_price": 11000,
                "stock_qty": 48,
                "min_stock": 15,
                "is_low_stock": False,
            },
            {
                "id": "prod_2",
                "name": "Biji Kopi Arabika Preanger 200g",
                "sku": "BK-003",
                "unit": "pouch",
                "price": 65000,
                "cost_price": 38000,
                "stock_qty": 4,
                "min_stock": 10,
                "is_low_stock": True,
            },
        ]

    def resolve_business_id(self, requested_business_id: str | None = None) -> str:
        return requested_business_id or self.business_id

    def get_business_context(self, business_id: str) -> dict[str, Any]:
        agents = [
            {
                "id": 1,
                "code": "kasir_agent",
                "name": "Agen Kasir",
                "description": "Mencatat transaksi dari chat/foto nota",
                "is_available": True,
                "is_active": True,
                "room_node": "Room_Finance",
            },
            {
                "id": 3,
                "code": "gudang_agent",
                "name": "Agen Gudang",
                "description": "Mengelola menu, stok barang, dan draf supplier",
                "is_available": True,
                "is_active": True,
                "room_node": "Room_Stock",
            },
            {
                "id": 8,
                "code": "penjadwal_agent",
                "name": "Agen Penjadwal",
                "description": "Mengatur jadwal booking pelanggan, antrean pesanan, serta jadwal laporan",
                "is_available": True,
                "is_active": True,
                "room_node": "Room_Stock",
            },
        ]
        return {
            "business": {"id": business_id, "name": "Toko Demo 3UMKM"},
            "preferences": {"autonomy_mode": self.autonomy_mode, "tone": self.tone},
            "agents": agents,
            "active_agents": agents,
        }

    def ensure_chat_session(
        self, business_id: str, session_id: str | None = None, channel: str = "web", title: str | None = None
    ) -> str:
        return session_id or "sess_demo_001"

    def add_chat_message(
        self, session_id: str, role: str, content: str, agent_id: int | None = None
    ) -> dict[str, Any]:
        row = {"id": len(self.messages) + 1, "session_id": session_id, "role": role, "content": content}
        self.messages.append(row)
        return row

    def get_recent_chat_messages(
        self, session_id: str, limit: int = 12
    ) -> list[dict[str, Any]]:
        matched = [m for m in self.messages if m.get("session_id") == session_id]
        return matched[-limit:]

    def get_whatsapp_connection(self, business_id: str) -> dict[str, Any] | None:
        return getattr(self, "_wa_conn", None)

    def upsert_whatsapp_connection(
        self,
        business_id: str,
        phone_number: str,
        provider: str = "fonnte",
        status: str = "pending",
    ) -> dict[str, Any]:
        self._wa_conn = {
            "business_id": business_id,
            "phone_number": phone_number,
            "provider": provider,
            "status": status,
            "connected_at": "2026-12-04T16:00:00Z" if status == "connected" else None,
        }
        return self._wa_conn

    def get_business_by_wa_phone(self, phone_number: str) -> dict[str, Any] | None:
        conn = getattr(self, "_wa_conn", None)
        if conn and conn.get("phone_number") == phone_number and conn.get("status") in {"connected", "pending"}:
            return {**conn, "business": {"id": self.business_id, "name": "Kedai Kopi Senja"}}
        return None

    def disconnect_whatsapp(self, business_id: str) -> dict[str, Any]:
        if getattr(self, "_wa_conn", None):
            self._wa_conn["status"] = "disconnected"
        return getattr(self, "_wa_conn", {"business_id": business_id, "status": "disconnected"})

    def get_or_create_whatsapp_session(self, business_id: str) -> str:
        return "sess_wa_001"

    def get_report_schedule(self, business_id: str) -> dict[str, Any] | None:
        return getattr(self, "_rep_sched", None)

    def upsert_report_schedule(
        self, business_id: str, is_active: bool, send_time: str | None = None
    ) -> dict[str, Any]:
        self._rep_sched = {"business_id": business_id, "is_active": is_active, "send_time": send_time or "20:00"}
        return self._rep_sched

    def get_products(self, business_id: str) -> list[dict[str, Any]]:
        return list(self.products)

    def apply_stock_mutations(
        self,
        business_id: str,
        mutations: list[dict[str, Any]],
        task_id: str | None = None,
    ) -> dict[str, Any]:
        created: list[dict[str, Any]] = []
        updated: list[dict[str, Any]] = []
        for m in mutations:
            if m["action"] == "create_product":
                new_p = {
                    "id": f"prod_{len(self.products) + 1}",
                    "name": m["product_name"],
                    "sku": m.get("sku"),
                    "unit": m.get("unit") or "pcs",
                    "price": float(m.get("price") or 0),
                    "cost_price": m.get("cost_price"),
                    "stock_qty": float(m.get("stock_qty") or 0),
                    "min_stock": float(m.get("min_stock") or 5),
                    "is_low_stock": False,
                }
                self.products.append(new_p)
                created.append(
                    {
                        "product_id": new_p["id"],
                        "product_name": new_p["name"],
                        "stock_qty": new_p["stock_qty"],
                        "min_stock": new_p["min_stock"],
                        "price": new_p["price"],
                        "unit": new_p["unit"],
                    }
                )
                self.stock_movements.append(
                    {
                        "business_id": business_id,
                        "product_id": new_p["id"],
                        "movement_type": "initial",
                        "qty_before": 0.0,
                        "qty_change": new_p["stock_qty"],
                        "qty_after": new_p["stock_qty"],
                        "source": "ai_agent",
                        "task_id": task_id,
                    }
                )
            elif m["action"] == "add_stock":
                for p in self.products:
                    if m["product_name"].lower() in p["name"].lower():
                        old_s = float(p["stock_qty"])
                        new_s = old_s + float(m.get("quantity_delta") or 0)
                        p["stock_qty"] = new_s
                        updated.append(
                            {
                                "product_id": p["id"],
                                "product_name": p["name"],
                                "old_stock": old_s,
                                "new_stock": new_s,
                                "price": p["price"],
                                "min_stock": p["min_stock"],
                                "unit": p["unit"],
                            }
                        )
                        self.stock_movements.append(
                            {
                                "business_id": business_id,
                                "product_id": p["id"],
                                "movement_type": "in",
                                "qty_before": old_s,
                                "qty_change": new_s - old_s,
                                "qty_after": new_s,
                                "source": "ai_agent",
                                "task_id": task_id,
                            }
                        )
                        break
        return {"created": created, "updated": updated, "deleted": [], "skipped": []}

    def apply_restock(
        self,
        business_id: str,
        restock_items: list[dict[str, Any]],
        task_id: str | None = None,
    ) -> list[dict[str, Any]]:
        updated: list[dict[str, Any]] = []
        for item in restock_items:
            raw_name = str(item.get("product_name", "")).strip()
            add_qty = float(item.get("suggested_order_qty", 0))
            for p in self.products:
                if raw_name.lower() in p["name"].lower():
                    old_s = float(p["stock_qty"])
                    new_s = old_s + add_qty
                    p["stock_qty"] = new_s
                    updated.append(
                        {
                            "product_id": p["id"],
                            "product_name": p["name"],
                            "old_stock": old_s,
                            "new_stock": new_s,
                        }
                    )
                    self.stock_movements.append(
                        {
                            "business_id": business_id,
                            "product_id": p["id"],
                            "movement_type": "in",
                            "qty_before": old_s,
                            "qty_change": add_qty,
                            "qty_after": new_s,
                            "source": "ai_agent",
                            "task_id": task_id,
                        }
                    )
                    break
        return updated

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
        t_id = f"task_{len(self.tasks) + 1}"
        code_map = {
            1: ("kasir_agent", "Room_Finance"),
            3: ("gudang_agent", "Room_Stock"),
            8: ("penjadwal_agent", "Room_Stock"),
        }
        code, room = code_map.get(agent_id, ("kasir_agent", "Room_Finance"))
        row = {
            "id": t_id,
            "business_id": business_id,
            "agent_id": agent_id,
            "action": action,
            "title": title,
            "payload": payload,
            "status": status,
            "requires_approval": requires_approval,
            "agents": {"id": agent_id, "code": code, "room_node": room},
        }
        self.tasks[t_id] = row
        return row

    def update_agent_task(
        self,
        task_id: str,
        status: str,
        result_summary: str | None = None,
        error_message: str | None = None,
        payload: dict[str, Any] | None = None,
        decided: bool = False,
    ) -> dict[str, Any]:
        row = self.tasks[task_id]
        row["status"] = status
        if result_summary is not None:
            row["result_summary"] = result_summary
        if error_message is not None:
            row["error_message"] = error_message
        if payload is not None:
            row["payload"] = payload
        return row

    def get_agent_task(self, task_id: str) -> dict[str, Any] | None:
        return self.tasks.get(task_id)

    def list_business_tasks(
        self, business_id: str, status: str | None = None, limit: int = 30
    ) -> list[dict[str, Any]]:
        rows = list(self.tasks.values())
        if status:
            rows = [r for r in rows if r.get("status") == status]
        return rows[:limit]

    def save_generated_content(
        self,
        business_id: str,
        agent_id: int | None,
        task_id: str | None,
        content_type: str,
        title: str,
        body: str,
    ) -> dict[str, Any]:
        docs = getattr(self, "generated_docs", None)
        if docs is None:
            docs = []
            self.generated_docs = docs
        row = {
            "id": f"doc_{len(docs) + 1}",
            "business_id": business_id,
            "agent_id": agent_id,
            "task_id": task_id,
            "type": content_type,
            "title": title,
            "body": body,
        }
        docs.append(row)
        return row

    def update_agent_live_status(
        self,
        business_id: str,
        agent_id: int,
        state: str,
        status_text: str | None = None,
        current_task_id: str | None = None,
    ) -> None:
        self.live_statuses[agent_id] = {
            "state": state,
            "status_text": status_text,
            "current_task_id": current_task_id,
        }

    def record_transaction(self, business_id: str, txn_type: str, amount: float, description: str, *args: Any) -> dict[str, Any]:
        txn = {"id": f"txn_{len(self.transactions) + 1}", "type": txn_type, "amount": amount, "description": description}
        self.transactions.append(txn)
        return {"transaction": txn, "matched_stock_items": []}


def test_health_and_openapi() -> None:
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert res.json()["catalog_agents_count"] == 8

    schema_res = client.get("/openapi.json")
    assert schema_res.status_code == 200
    assert "/api/v1/orchestrate" in schema_res.json()["paths"]


def test_poster_svg_fallback(tmp_path: Path) -> None:
    asset = generate_poster_asset(
        visual_prompt="iced palm sugar latte",
        headline="DISKON SORE 20%",
        subheadline="Kopi Susu Gula Aren Segar",
        business_name="Toko Demo 3UMKM",
        output_dir=tmp_path,
    )
    assert asset["format"] in ("svg", "png")
    assert (tmp_path / asset["file_name"]).exists()


def test_langgraph_multi_agent_and_hitl_approval_and_ws() -> None:
    fake_repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: fake_repo

    fake_plan = ExecutionPlan(
        goal_summary="Catat penjualan kopi dan periksa stok gudang",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="kasir_agent",
                task_title="Catat penjualan 5 botol Kopi Susu",
                instruction="Catat pemasukan penjualan 5 Kopi Susu Gula Aren",
                reason="Ada transaksi penjualan",
            ),
            PlannedStep(
                step_number=2,
                agent_code="gudang_agent",
                task_title="Audit stok biji kopi",
                instruction="Cek barang yang stoknya di bawah minimum",
                reason="Memastikan bahan baku aman",
            ),
        ],
    )

    fake_kasir = KasirExtraction(
        transaction_type="income",
        category_name="Penjualan",
        total_amount=110000,
        description="Penjualan 5 botol Kopi Susu Gula Aren",
        items=[ExtractedReceiptItem(product_name="Kopi Susu Gula Aren 250ml", quantity=5, unit_price=22000)],
    )

    fake_gudang = GudangOutput(
        intent="audit_po",
        summary="Biji Kopi Arabika Preanger menipis (sisa 4 dari min 10).",
        needs_restock=True,
        supplier_message_draft="Halo Supplier, mohon kirim 15 pouch Biji Kopi Arabika Preanger.",
        restock_items=[
            RestockItemDraft(
                product_name="Biji Kopi Arabika Preanger 200g",
                sku="BK-003",
                current_stock=4,
                min_stock=10,
                suggested_order_qty=15,
                estimated_unit_cost=38000,
            )
        ],
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            mock_runner.ainvoke = AsyncMock(return_value=fake_plan)
        elif schema_cls is GudangOutput:
            mock_runner.ainvoke = AsyncMock(return_value=fake_gudang)
        return mock_runner

    class FakeChatLLM:
        async def ainvoke(self, messages: Any) -> Any:
            resp = MagicMock()
            resp.content = "Tim selesai: Kasir menyiapkan draf Rp110.000 & Gudang menyiapkan draf PO Biji Kopi. Mohon setujui di panel tugas."
            return resp

    client = TestClient(app)
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=FakeChatLLM()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.get_chat_model", return_value=FakeChatLLM()),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.extract_receipt_multimodal", return_value=fake_kasir),
    ):
        with client.websocket_connect(f"/ws/3d-events/{fake_repo.business_id}") as ws:
            ready_msg = ws.receive_json()
            assert ready_msg["type"] == "connection.ready"

            res = client.post(
                "/api/v1/orchestrate",
                json={
                    "business_id": fake_repo.business_id,
                    "message": "Tolong catat penjualan 5 Kopi Susu Gula Aren lalu cek stok gudang ya",
                },
            )
            assert res.status_code == 200
            body = res.json()
            assert len(body["steps"]) == 2
            assert body["steps"][0]["agent_code"] == "kasir_agent"
            assert body["steps"][0]["status"] == "awaiting_approval"
            assert body["steps"][1]["agent_code"] == "gudang_agent"
            assert body["steps"][1]["status"] == "awaiting_approval"
            assert len(body["pending_approvals"]) == 2

            # Pastikan event WebSocket 3D terpancar lengkap (run.started, handoff, approval.required, run.completed)
            ws_events = []
            while len(ws_events) < 6:
                ws_events.append(ws.receive_json())
            event_types = {e["type"] for e in ws_events}
            assert "run.started" in event_types
            assert "agent.handoff" in event_types
            assert "approval.required" in event_types

            # Uji persetujuan Human-in-the-Loop (HITL) untuk task Kasir
            kasir_task_id = body["steps"][0]["task_id"]
            decide_res = client.post(
                f"/api/v1/tasks/{kasir_task_id}/decide",
                json={"decision": "approve", "note": "Lanjut catat"},
            )
            assert decide_res.status_code == 200
            assert decide_res.json()["task"]["status"] == "completed"
            assert len(fake_repo.transactions) == 1
            assert fake_repo.transactions[0]["amount"] == 110000

    app.dependency_overrides.clear()


def test_direct_menu_creation_and_stock_addition_allow_all() -> None:
    fake_repo = FakeBusinessRepo(autonomy_mode="allow_all")
    app.dependency_overrides[get_repo] = lambda: fake_repo

    fake_plan = ExecutionPlan(
        goal_summary="Tambah menu baru Sour Bread dan tambah stok Kopi Susu",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="gudang_agent",
                task_title="Tambah Sour Bread & stok Kopi Susu",
                instruction="Tambahkan produk baru Sour Bread stok 3 min 2 harga 5000 dan tambah stok Kopi Susu 5 botol",
                reason="Perubahan langsung inventaris dan menu",
            )
        ],
    )

    fake_gudang = GudangOutput(
        intent="direct_mutation",
        summary="Menambahkan Sour Bread dan menambah stok Kopi Susu.",
        mutations=[
            StockMutationItem(
                action="create_product",
                product_name="Sour Bread",
                stock_qty=3,
                min_stock=2,
                price=5000,
                unit="pcs",
            ),
            StockMutationItem(
                action="add_stock",
                product_name="Kopi Susu Gula Aren",
                quantity_delta=5,
            ),
        ],
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            mock_runner.ainvoke = AsyncMock(return_value=fake_plan)
        elif schema_cls is GudangOutput:
            mock_runner.ainvoke = AsyncMock(return_value=fake_gudang)
        return mock_runner

    class FakeChatLLM:
        async def ainvoke(self, messages: Any) -> Any:
            resp = MagicMock()
            resp.content = "Menu Sour Bread (stok 3, harga Rp5.000) dan penambahan stok Kopi Susu (+5) berhasil disimpan."
            return resp

    client = TestClient(app)
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=FakeChatLLM()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=fake_structured_factory),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={
                "business_id": fake_repo.business_id,
                "message": "Tambahkan menu baru Sour Bread stok awal 3 minimum 2 harga 5000, dan tambah stok Kopi Susu 5 botol",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["steps"][0]["status"] == "completed"
        assert body["pending_approvals"] == []
        assert any(p["name"] == "Sour Bread" and p["stock_qty"] == 3 and p["price"] == 5000 for p in fake_repo.products)
        assert fake_repo.products[0]["stock_qty"] == 53

    app.dependency_overrides.clear()


def test_incomplete_stock_and_unmatched_add_stock_return_needs_clarification() -> None:
    fake_repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: fake_repo

    fake_plan = ExecutionPlan(
        goal_summary="Tambahkan stok Kue Pangsit",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="gudang_agent",
                task_title="Tambah stok Kue Pangsit",
                instruction="Tambahkan stok baru Kue Pangsit",
                reason="Permintaan inventaris",
            )
        ],
    )

    # Case 1: LLM memilih add_stock untuk barang baru yang belum ada & tanpa harga/min_stock
    fake_gudang = GudangOutput(
        intent="direct_mutation",
        summary="Menambah Kue Pangsit",
        needs_restock=False,
        mutations=[
            StockMutationItem(
                action="add_stock",
                product_name="Kue Pangsit",
                quantity_delta=10,
            )
        ],
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            mock_runner.ainvoke = AsyncMock(return_value=fake_plan)
        elif schema_cls is GudangOutput:
            mock_runner.ainvoke = AsyncMock(return_value=fake_gudang)
        return mock_runner

    class FakeChatLLM:
        async def ainvoke(self, messages: Any) -> Any:
            resp = MagicMock()
            resp.content = "Mohon lengkapi harga jual dan batas minimum stok untuk Kue Pangsit terlebih dahulu."
            return resp

    client = TestClient(app)
    initial_count = len(fake_repo.products)
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=FakeChatLLM()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=fake_structured_factory),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={
                "business_id": fake_repo.business_id,
                "message": "tambahkan stok baru kue pangsit 10",
            },
        )
        assert res.status_code == 200
        body = res.json()
        step = body["steps"][0]
        assert step["status"] == "needs_clarification"
        assert step["requires_approval"] is False
        assert body["pending_approvals"] == []
        assert len(fake_repo.products) == initial_count
        form = step["data"]["clarification_form"]
        assert form["kind"] == "stok"
        assert form["action"] == "create_product"
        assert form["prefill"]["product_name"] == "Kue Pangsit"
        assert form["prefill"]["stock_qty"] == 10
        saved_task = fake_repo.tasks[step["task_id"]]
        assert saved_task["status"] == "failed"
        assert saved_task["payload"]["needs_clarification"] is True

    app.dependency_overrides.clear()


def test_invalid_transaction_blocks_approval_and_returns_clarification_form() -> None:
    fake_repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: fake_repo

    fake_plan = ExecutionPlan(
        goal_summary="Catat pengeluaran",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="kasir_agent",
                task_title="Catat pengeluaran",
                instruction="Catat pengeluaran",
                reason="Transaksi kas",
            )
        ],
    )

    fake_kasir = KasirExtraction(
        transaction_type="expense",
        category_name="Operasional",
        total_amount=5_000_000_000,  # > 1 miliar -> ditolak!
        description="Beli gedung",
        transaction_date="1945-08-17",  # di luar batas 5 tahun -> ditolak!
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            mock_runner.ainvoke = AsyncMock(return_value=fake_plan)
        return mock_runner

    class FakeChatLLM:
        async def ainvoke(self, messages: Any) -> Any:
            resp = MagicMock()
            resp.content = "Nominal melebihi batas Rp 1 miliar dan tanggal di luar rentang yang diizinkan."
            return resp

    client = TestClient(app)
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=FakeChatLLM()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.extract_receipt_multimodal", return_value=fake_kasir),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={
                "business_id": fake_repo.business_id,
                "message": "catat pengeluaran 5 miliar tahun 1945",
            },
        )
        assert res.status_code == 200
        body = res.json()
        step = body["steps"][0]
        assert step["status"] == "needs_clarification"
        assert step["requires_approval"] is False
        assert body["pending_approvals"] == []
        assert step["data"]["clarification_form"]["kind"] == "keuangan"
        assert len(step["data"]["clarification_form"]["errors"]) == 2
        saved_task = fake_repo.tasks[step["task_id"]]
        assert saved_task["status"] == "failed"
        assert saved_task["payload"]["needs_clarification"] is True

    app.dependency_overrides.clear()



def test_whatsapp_connect_test_disconnect_and_webhook_flow() -> None:
    from be_orchestrator.api.deps import get_service_repo
    from be_orchestrator.integrations.whatsapp import (
        format_reply_for_whatsapp,
        normalize_phone_number,
        parse_incoming_webhook,
        send_wa_image,
    )
    import asyncio

    assert normalize_phone_number("0812-3456-7890") == "6281234567890"
    assert format_reply_for_whatsapp("### Judul\nTotal **Rp 50.000**") == "Judul\nTotal *Rp 50.000*"

    svg_res = asyncio.run(send_wa_image("081234567890", "https://example.com/poster.svg"))
    assert svg_res["skipped"] is True

    parsed = parse_incoming_webhook("fonnte", {"sender": "081234567890", "message": "Halo Bima"})
    assert parsed.sender_phone == "081234567890"
    assert parsed.text == "Halo Bima"
    assert parsed.is_from_me is False

    meta_parsed = parse_incoming_webhook(
        "meta_cloud",
        {
            "entry": [
                {
                    "changes": [
                        {
                            "value": {
                                "messages": [
                                    {
                                        "from": "6281234567890",
                                        "image": {"id": "media_123", "caption": "Nota belanja", "mime_type": "image/jpeg"},
                                    }
                                ]
                            }
                        }
                    ]
                }
            ]
        },
    )
    assert meta_parsed.media_url == "meta_media:media_123"
    assert meta_parsed.text == "Nota belanja"

    ignored_group = parse_incoming_webhook("fonnte", {"sender": "12345@g.us", "message": "Hi"})
    assert ignored_group.is_group is True

    fake_repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: fake_repo
    app.dependency_overrides[get_service_repo] = lambda: fake_repo
    client = TestClient(app)

    res_verify = client.get(
        "/api/v1/webhooks/whatsapp?hub.mode=subscribe&hub.challenge=challenge_xyz"
    )
    assert res_verify.status_code == 200
    assert res_verify.text == "challenge_xyz"

    res_conn = client.post(
        f"/api/v1/businesses/{fake_repo.business_id}/whatsapp/connect",
        json={"phone_number": "081234567890"},
    )
    assert res_conn.status_code == 200
    body_conn = res_conn.json()
    assert body_conn["connection"]["phone_number"] == "6281234567890"
    assert body_conn["connection"]["status"] == "connected"

    res_test = client.post(
        f"/api/v1/businesses/{fake_repo.business_id}/whatsapp/test",
        json={"message": "Tes WA"},
    )
    assert res_test.status_code == 200

    res_wh_ignore = client.post(
        "/api/v1/webhooks/whatsapp",
        json={"sender": "6281234567890", "message": "self", "fromMe": True},
    )
    assert res_wh_ignore.status_code == 200
    assert res_wh_ignore.json()["status"] == "ignored"

    res_disc = client.delete(
        f"/api/v1/businesses/{fake_repo.business_id}/whatsapp/disconnect"
    )
    assert res_disc.status_code == 200
    assert res_disc.json()["connection"]["status"] == "disconnected"

    app.dependency_overrides.clear()


def test_generate_auto_sku_format_and_uniqueness() -> None:
    from be_orchestrator.db.supabase_client import generate_auto_sku

    assert generate_auto_sku("Kopi Susu Aren", []) == "KSA-001"
    assert generate_auto_sku("Es Matcha", []) == "EMA-001"
    assert generate_auto_sku("Es Matcha", ["EMA-001"]) == "EMA-002"
    assert generate_auto_sku("Gula", ["GUL-001", "gul-002"]) == "GUL-003"


def test_penjadwal_agent_booking_and_hitl_approval() -> None:
    fake_repo = FakeBusinessRepo(autonomy_mode="ask_first")
    app.dependency_overrides[get_repo] = lambda: fake_repo

    fake_plan = ExecutionPlan(
        goal_summary="Jadwalkan booking pesanan katering 30 porsi",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="penjadwal_agent",
                task_title="Jadwalkan booking katering Ibu Rina",
                instruction="Catat jadwal booking pesanan katering 30 porsi atas nama Ibu Rina besok pukul 10:00",
                reason="Pengaturan jadwal booking pesanan",
            )
        ],
    )

    fake_penjadwal = PenjadwalOutput(
        intent="create_booking_or_schedule",
        title="Jadwal Booking Katering Ibu Rina",
        summary="Booking katering 30 porsi Ibu Rina dijadwalkan pada 2026-12-09 pukul 10:00.",
        schedule_entries=[
            ScheduleEntryDraft(
                customer_or_topic="Ibu Rina",
                service_or_item="Katering 30 porsi",
                scheduled_date="2026-12-09",
                scheduled_time="10:00",
                notes="Siapkan kemasan box",
            )
        ],
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            mock_runner.ainvoke = AsyncMock(return_value=fake_plan)
        elif schema_cls is PenjadwalOutput:
            mock_runner.ainvoke = AsyncMock(return_value=fake_penjadwal)
        return mock_runner

    class FakeChatLLM:
        async def ainvoke(self, messages: Any) -> Any:
            resp = MagicMock()
            resp.content = "Draf jadwal booking katering Ibu Rina siap, silakan klik Setujui untuk menyimpan."
            return resp

    client = TestClient(app)
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=FakeChatLLM()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=fake_structured_factory),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={
                "business_id": fake_repo.business_id,
                "message": "Tolong jadwalkan booking katering 30 porsi Ibu Rina besok jam 10 pagi",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert len(body["steps"]) == 1
        assert body["steps"][0]["agent_code"] == "penjadwal_agent"
        assert body["steps"][0]["status"] == "awaiting_approval"
        assert len(body["pending_approvals"]) == 1

        task_id = body["steps"][0]["task_id"]
        decide_res = client.post(
            f"/api/v1/tasks/{task_id}/decide",
            json={"decision": "approve", "note": "Oke simpan jadwal"},
        )
        assert decide_res.status_code == 200
        assert decide_res.json()["task"]["status"] == "completed"
        assert len(getattr(fake_repo, "generated_docs", [])) == 1
        assert "Ibu Rina" in fake_repo.generated_docs[0]["body"]

    app.dependency_overrides.clear()


def test_ai_timeout_marks_task_failed_instead_of_in_progress() -> None:
    fake_repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: fake_repo

    fake_plan = ExecutionPlan(
        goal_summary="Catat transaksi kasir",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="kasir_agent",
                task_title="Catat transaksi",
                instruction="Catat penjualan kopi",
                reason="Permintaan kasir",
            )
        ],
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            mock_runner.ainvoke = AsyncMock(return_value=fake_plan)
        return mock_runner

    client = TestClient(app, raise_server_exceptions=False)
    with (
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch(
            "be_orchestrator.agents.specialists.extract_receipt_multimodal",
            side_effect=TimeoutError("Gemini API timeout after 30s"),
        ),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={
                "business_id": fake_repo.business_id,
                "message": "catat penjualan kopi 5 botol",
            },
        )
        assert res.status_code >= 500
        assert "task_1" in fake_repo.tasks
        assert fake_repo.tasks["task_1"]["status"] == "failed"
        assert "Gemini API timeout" in (fake_repo.tasks["task_1"].get("error_message") or "")

    app.dependency_overrides.clear()


def test_gudang_hitl_approval_records_stock_movement_and_reject_note() -> None:
    from be_orchestrator.db.supabase_client import BusinessRepository

    fake_repo = FakeBusinessRepo(autonomy_mode="ask_first")
    app.dependency_overrides[get_repo] = lambda: fake_repo

    fake_plan = ExecutionPlan(
        goal_summary="Tambah stok kopi",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="gudang_agent",
                task_title="Tambah stok Kopi Susu",
                instruction="Tambah stok Kopi Susu Gula Aren 10 botol",
                reason="Barang baru masuk",
            )
        ],
    )
    fake_gudang = GudangOutput(
        intent="direct_mutation",
        summary="Draf tambah stok 10 botol Kopi Susu Gula Aren.",
        mutations=[
            StockMutationItem(
                action="add_stock",
                product_name="Kopi Susu Gula Aren 250ml",
                quantity_delta=10,
                unit="botol",
            )
        ],
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            mock_runner.ainvoke = AsyncMock(return_value=fake_plan)
        elif schema_cls is GudangOutput:
            mock_runner.ainvoke = AsyncMock(return_value=fake_gudang)
        return mock_runner

    class FakeChatLLM:
        async def ainvoke(self, messages: Any) -> Any:
            resp = MagicMock()
            resp.content = "Siap menunggu persetujuan."
            return resp

    client = TestClient(app)
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=FakeChatLLM()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=fake_structured_factory),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={
                "business_id": fake_repo.business_id,
                "message": "tambah stok kopi susu 10 botol",
            },
        )
        assert res.status_code == 200
        task_id = res.json()["pending_approvals"][0]["task_id"]

        res_approve = client.post(
            f"/api/v1/tasks/{task_id}/decide",
            json={"decision": "approve"},
        )
        assert res_approve.status_code == 200
        assert len(fake_repo.stock_movements) == 1
        mv = fake_repo.stock_movements[0]
        assert mv["source"] == "ai_agent"
        assert mv["task_id"] == task_id
        assert mv["qty_change"] == 10

        # Buat satu tugas menunggu persetujuan lagi untuk uji penolakan dengan catatan
        task_reject = fake_repo.create_agent_task(
            fake_repo.business_id,
            3,
            "update_stock",
            "Kurangi stok",
            {"mutations": []},
            "awaiting_approval",
            True,
        )
        res_reject = client.post(
            f"/api/v1/tasks/{task_reject['id']}/decide",
            json={"decision": "reject", "note": "Salah input jumlah barang"},
        )
        assert res_reject.status_code == 200
        rejected_row = res_reject.json()["task"]
        assert rejected_row["status"] == "rejected"
        assert rejected_row["payload"]["approval_note"] == "Salah input jumlah barang"
        assert "Salah input jumlah barang" in rejected_row["result_summary"]

    # Verifikasi langsung method _record_stock_movement pada BusinessRepository nyata (dengan mock client)
    inserted_rows: list[dict[str, Any]] = []

    class _QueryStub:
        def __init__(self, table_name: str) -> None:
            self._table = table_name

        def select(self, *args: Any, **kwargs: Any) -> "_QueryStub":
            return self

        def eq(self, *args: Any, **kwargs: Any) -> "_QueryStub":
            return self

        def order(self, *args: Any, **kwargs: Any) -> "_QueryStub":
            return self

        def limit(self, *args: Any, **kwargs: Any) -> "_QueryStub":
            return self

        def insert(self, payload: dict[str, Any]) -> "_QueryStub":
            if self._table == "stock_movements":
                inserted_rows.append(payload)
            return self

        def execute(self) -> MagicMock:
            res = MagicMock()
            res.data = []
            return res

    mock_sb = MagicMock()
    mock_sb.table.side_effect = lambda name: _QueryStub(name)
    repo = BusinessRepository(mock_sb)
    repo._record_stock_movement(
        "biz-1",
        "prod-1",
        10.0,
        15.0,
        unit="pcs",
        task_id="task-uuid-1",
        note="Restock test",
    )
    assert len(inserted_rows) == 1
    assert inserted_rows[0]["source"] == "ai_agent"
    assert inserted_rows[0]["task_id"] == "task-uuid-1"
    assert inserted_rows[0]["qty_change"] == 5.0
    assert inserted_rows[0]["movement_type"] == "in"

    app.dependency_overrides.clear()


def test_gudang_ai_estimated_values_require_approval_even_in_allow_all() -> None:
    fake_repo = FakeBusinessRepo(autonomy_mode="allow_all")
    initial_product_count = len(fake_repo.products)
    app.dependency_overrides[get_repo] = lambda: fake_repo

    fake_plan = ExecutionPlan(
        goal_summary="Siapkan rekomendasi harga dan stok Croissant Keju",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="gudang_agent",
                task_title="Tambah produk Croissant Keju",
                instruction="Hitung estimasi harga dan stok awal untuk Croissant Keju",
                reason="User meminta perhitungan AI",
            )
        ],
    )
    fake_gudang_estimated = GudangOutput(
        intent="direct_mutation",
        summary="Usulan Croissant Keju harga Rp 22.000, stok 20 pcs, min 5 pcs.",
        uses_estimated_values=False,  # Sengaja False untuk uji guard deterministik juga!
        mutations=[
            StockMutationItem(
                action="create_product",
                product_name="Croissant Keju",
                price=22000,
                stock_qty=20,
                min_stock=5,
                unit="pcs",
            )
        ],
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            mock_runner.ainvoke = AsyncMock(return_value=fake_plan)
        elif schema_cls is GudangOutput:
            mock_runner.ainvoke = AsyncMock(return_value=fake_gudang_estimated)
        return mock_runner

    class FakeChatLLM:
        async def ainvoke(self, messages: Any) -> Any:
            resp = MagicMock()
            resp.content = "Saya mengusulkan Croissant Keju dengan harga jual Rp 22.000, stok 20 pcs, min 5 pcs. Tekan Setujui untuk menyimpan."
            return resp

    client = TestClient(app)
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=FakeChatLLM()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=fake_structured_factory),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={
                "business_id": fake_repo.business_id,
                "message": "oke isi sesuai perhitungan kamu saja",
            },
        )
        assert res.status_code == 200
        body = res.json()
        # Tidak langsung masuk DB walau autonomy_mode == allow_all
        assert len(fake_repo.products) == initial_product_count
        assert body["steps"][0]["status"] == "awaiting_approval"
        assert body["steps"][0]["requires_approval"] is True
        assert "Rp 22.000" in body["steps"][0]["summary"]
        assert len(body["pending_approvals"]) == 1

        # Baru masuk DB setelah pemilik menekan Setujui
        task_id = body["pending_approvals"][0]["task_id"]
        approve_res = client.post(
            f"/api/v1/tasks/{task_id}/decide",
            json={"decision": "approve"},
        )
        assert approve_res.status_code == 200
        assert len(fake_repo.products) == initial_product_count + 1
        assert any(p["name"] == "Croissant Keju" for p in fake_repo.products)

    app.dependency_overrides.clear()


def test_tone_preference_propagated_to_planner_and_synthesizer() -> None:
    from be_orchestrator.agents.specialists import describe_agent_tone

    fake_repo = FakeBusinessRepo(tone="formal")
    app.dependency_overrides[get_repo] = lambda: fake_repo

    captured_planner_prompts: list[str] = []
    captured_synth_prompts: list[str] = []

    fake_plan = ExecutionPlan(
        goal_summary="Cek stok gudang",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="gudang_agent",
                task_title="Cek stok",
                instruction="Cek stok produk saat ini",
                reason="Permintaan pengecekan stok",
            )
        ],
    )
    fake_gudang = GudangOutput(
        intent="info_only",
        summary="Stok Kopi Susu Gula Aren saat ini 48 botol.",
        mutations=[],
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            async def _capture_plan(messages: Any) -> Any:
                captured_planner_prompts.append(str(messages[0].content))
                return fake_plan

            mock_runner.ainvoke = AsyncMock(side_effect=_capture_plan)
        elif schema_cls is GudangOutput:
            mock_runner.ainvoke = AsyncMock(return_value=fake_gudang)
        return mock_runner

    class FakeChatLLM:
        async def ainvoke(self, messages: Any) -> Any:
            captured_synth_prompts.append(str(messages[0].content))
            resp = MagicMock()
            resp.content = "Berikut laporan stok saat ini: Kopi Susu Gula Aren berjumlah 48 botol."
            return resp

    client = TestClient(app)
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=FakeChatLLM()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=fake_structured_factory),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": fake_repo.business_id, "message": "cek stok kopi"},
        )
        assert res.status_code == 200

    formal_guidance = describe_agent_tone("formal")
    assert captured_planner_prompts and formal_guidance in captured_planner_prompts[0]
    assert captured_synth_prompts and formal_guidance in captured_synth_prompts[0]
    assert "dan ramah" not in captured_synth_prompts[0]

    app.dependency_overrides.clear()


def test_empty_or_none_synthesizer_reply_returns_safe_fallback() -> None:
    from be_orchestrator.agents.llm import extract_text_content

    assert extract_text_content(None) == ""
    assert extract_text_content("   ") == ""
    assert extract_text_content([{"text": "Halo"}, {"text": None}]) == "Halo"

    fake_repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: fake_repo

    fake_plan = ExecutionPlan(
        goal_summary="Cek stok gudang",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code="gudang_agent",
                task_title="Cek stok",
                instruction="Cek stok",
                reason="Permintaan stok",
            )
        ],
    )
    fake_gudang = GudangOutput(
        intent="info_only",
        summary="Stok Kopi Susu 48 botol.",
        mutations=[],
    )

    def fake_structured_factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        mock_runner = MagicMock()
        if schema_cls is ExecutionPlan:
            mock_runner.ainvoke = AsyncMock(return_value=fake_plan)
        elif schema_cls is GudangOutput:
            mock_runner.ainvoke = AsyncMock(return_value=fake_gudang)
        return mock_runner

    class EmptyChatLLM:
        async def ainvoke(self, messages: Any) -> Any:
            resp = MagicMock()
            resp.content = None
            return resp

    client = TestClient(app)
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=EmptyChatLLM()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=fake_structured_factory),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=fake_structured_factory),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": fake_repo.business_id, "message": "cek stok"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["final_reply"] != ""
        assert body["final_reply"] != "None"
        assert "Stok Kopi Susu 48 botol." in body["final_reply"]

    app.dependency_overrides.clear()
