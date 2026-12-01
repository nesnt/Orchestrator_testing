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
    PlannedStep,
    RestockItemDraft,
)


class FakeBusinessRepo:
    def __init__(self) -> None:
        self.business_id = "dda7f77a-e926-47a8-ae30-18de86412633"
        self.tasks: dict[str, dict[str, Any]] = {}
        self.live_statuses: dict[int, dict[str, Any]] = {}
        self.transactions: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []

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
                "description": "Memantau stok dan draf supplier",
                "is_available": True,
                "is_active": True,
                "room_node": "Room_Stock",
            },
        ]
        return {
            "business": {"id": business_id, "name": "Toko Demo 3UMKM"},
            "preferences": {"autonomy_mode": "ask_first", "tone": "friendly"},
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

    def get_products(self, business_id: str) -> list[dict[str, Any]]:
        return [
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
        code_map = {1: ("kasir_agent", "Room_Finance"), 3: ("gudang_agent", "Room_Stock")}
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
        if payload is not None:
            row["payload"] = payload
        return row

    def get_agent_task(self, task_id: str) -> dict[str, Any] | None:
        return self.tasks.get(task_id)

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
    assert res.json()["catalog_agents_count"] == 7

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
