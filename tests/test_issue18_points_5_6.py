"""Verification tests for GitHub issue #18, sections 5 (WhatsApp) and 6 (AI resilience).

Each test maps to one checklist bullet. Tests marked xfail(strict=True) document a
bullet that does not work yet: they assert the expected behavior and fail against
the current code. Bullets that need a real LLM provider are marked skip.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from be_orchestrator.api.deps import get_repo, get_service_repo
from be_orchestrator.integrations.whatsapp import normalize_phone_number
from be_orchestrator.main import app
from be_orchestrator.schemas import (
    ExecutionPlan,
    ExtractedReceiptItem,
    KasirExtraction,
    OrchestrateResponse,
    PlannedStep,
)
from test_orchestrator import FakeBusinessRepo

BUSINESS_ID = "dda7f77a-e926-47a8-ae30-18de86412633"
OWNER_PHONE = "6281234567890"

class _ChatStub:
    content = "Tim selesai. Ringkasan sudah disiapkan."

    async def ainvoke(self, messages: Any) -> Any:
        resp = MagicMock()
        resp.content = self.content
        return resp


def _plan(
    agent_code: str = "kasir_agent",
    instruction: str = "Catat penjualan kopi",
    goal: str = "Uji perintah",
    direct_reply: str | None = None,
) -> ExecutionPlan:
    return ExecutionPlan(
        goal_summary=goal,
        direct_reply_if_no_agent=direct_reply,
        steps=[
            PlannedStep(
                step_number=1,
                agent_code=agent_code,
                task_title="Uji tugas",
                instruction=instruction,
                reason="Verifikasi issue #18",
            )
        ]
        if direct_reply is None
        else [],
    )


def _kasir() -> KasirExtraction:
    return KasirExtraction(
        transaction_type="income",
        category_name="Penjualan",
        total_amount=110000,
        description="Penjualan 5 botol Kopi Susu Gula Aren",
        items=[
            ExtractedReceiptItem(
                product_name="Kopi Susu Gula Aren 250ml",
                quantity=5,
                unit_price=22000,
            )
        ],
    )


def _patch_llms(plan_runner: Any):
    def factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        runner = MagicMock()
        if schema_cls is ExecutionPlan:
            runner.ainvoke = plan_runner
        return runner

    return (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=_ChatStub()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=factory),
        patch("be_orchestrator.agents.specialists.get_chat_model", return_value=_ChatStub()),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=factory),
    )


def _registered_repo(autonomy_mode: str = "ask_first") -> FakeBusinessRepo:
    repo = FakeBusinessRepo(autonomy_mode=autonomy_mode)
    repo.upsert_whatsapp_connection(BUSINESS_ID, OWNER_PHONE, "fonnte", "connected")
    return repo


def _wa_client(repo: FakeBusinessRepo) -> TestClient:
    app.dependency_overrides[get_repo] = lambda: repo
    app.dependency_overrides[get_service_repo] = lambda: repo
    return TestClient(app)


# ============================================================================
# SECTION 5 — WHATSAPP
# ============================================================================
def test_5_1_wa_status_reflects_real_connection_state() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)

    with patch(
        "be_orchestrator.api.routes.send_wa_text",
        new=AsyncMock(return_value={"sent": True, "simulated": False}),
    ):
        res = client.post(
            f"/api/v1/businesses/{BUSINESS_ID}/whatsapp/connect",
            json={"phone_number": "0812-3456-7890"},
        )
    assert res.status_code == 200

    status = client.get(f"/api/v1/businesses/{BUSINESS_ID}/whatsapp").json()
    assert status["connection"]["status"] == "connected"
    assert status["connection"]["phone_number"] == OWNER_PHONE
    assert "provider" in status and "wa_configured" in status and "bot_number" in status

    # Bila gateway belum mengirim pesan, status tidak boleh diklaim "connected".
    with patch(
        "be_orchestrator.api.routes.send_wa_text",
        new=AsyncMock(return_value={"sent": False, "simulated": True}),
    ):
        client.post(
            f"/api/v1/businesses/{BUSINESS_ID}/whatsapp/connect",
            json={"phone_number": "0812-3456-7890"},
        )
    status2 = client.get(f"/api/v1/businesses/{BUSINESS_ID}/whatsapp").json()
    assert status2["connection"]["status"] == "pending"

    app.dependency_overrides.clear()


def test_5_2_owner_number_is_routed_to_manager() -> None:
    repo = _registered_repo()
    client = _wa_client(repo)
    orch_reply = OrchestrateResponse(
        run_id="run_wa_1",
        business_id=BUSINESS_ID,
        session_id="sess_wa_001",
        goal_summary="Catat penjualan",
        final_reply="Catatan penjualan sudah disiapkan, tunggu persetujuan.",
        steps=[],
        pending_approvals=[],
    )
    send = AsyncMock(return_value={"sent": True})
    with (
        patch(
            "be_orchestrator.api.routes.run_orchestration",
            new=AsyncMock(return_value=orch_reply),
        ) as orch,
        patch("be_orchestrator.api.routes.send_wa_text", new=send),
    ):
        res = client.post(
            "/api/v1/webhooks/whatsapp",
            json={"sender": "081234567890", "message": "catat penjualan kopi 5 botol"},
        )
    assert res.status_code == 200
    assert res.json()["status"] == "accepted"
    assert orch.await_count == 1
    kwargs = orch.await_args.kwargs
    assert kwargs["channel"] == "whatsapp"
    assert kwargs["session_id"] == "sess_wa_001"
    assert kwargs["message"] == "catat penjualan kopi 5 botol"
    assert send.await_count == 1
    assert send.await_args.args[0] == OWNER_PHONE
    assert "tunggu persetujuan" in send.await_args.args[1]

    app.dependency_overrides.clear()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Belum ada pemisahan nomor pelanggan. Semua nomor tak terdaftar hanya diberi "
        "pesan 'belum terhubung' dan tidak diarahkan ke balas_chat_agent."
    ),
)
def test_5_3_customer_number_is_routed_to_balas_chat_agent() -> None:
    repo = _registered_repo()
    client = _wa_client(repo)
    send = AsyncMock(return_value={"sent": True})
    with (
        patch(
            "be_orchestrator.api.routes.run_orchestration",
            new=AsyncMock(
                return_value=OrchestrateResponse(
                    run_id="run_cust",
                    business_id=BUSINESS_ID,
                    session_id="sess_wa_001",
                    goal_summary="Balas pelanggan",
                    final_reply="Harga Kopi Susu Rp 22.000.",
                    steps=[],
                )
            ),
        ) as orch,
        patch("be_orchestrator.api.routes.send_wa_text", new=send),
    ):
        client.post(
            "/api/v1/webhooks/whatsapp",
            json={"sender": "628999888777", "message": "berapa harga kopi susu?"},
        )
    assert orch.await_count == 1
    assert "balas_chat" in str(orch.await_args.kwargs).lower()

    app.dependency_overrides.clear()


def test_5_4_unknown_number_cannot_give_commands() -> None:
    repo = _registered_repo()
    client = _wa_client(repo)
    send = AsyncMock(return_value={"sent": True})
    with (
        patch("be_orchestrator.api.routes.run_orchestration", new=AsyncMock()) as orch,
        patch("be_orchestrator.api.routes.send_wa_text", new=send),
    ):
        res = client.post(
            "/api/v1/webhooks/whatsapp",
            json={"sender": "628777666555", "message": "catat kas masuk 100000"},
        )
    assert res.status_code == 200
    assert orch.await_count == 0
    assert repo.tasks == {}
    assert repo.transactions == []
    assert send.await_count == 1
    assert "belum terhubung" in send.await_args.args[1].lower()

    app.dependency_overrides.clear()


def test_5_5_phone_number_formats_are_normalized() -> None:
    for raw in (
        "0812-3456-7890",
        "081234567890",
        "6281234567890",
        "+62 812 3456 7890",
        "62812-3456-7890",
        "81234567890",
    ):
        assert normalize_phone_number(raw) == OWNER_PHONE, raw
    with pytest.raises(ValueError):
        normalize_phone_number("abc")
    with pytest.raises(ValueError):
        normalize_phone_number("12345")


def test_5_6_wa_command_appears_in_dashboard_data() -> None:
    repo = _registered_repo()
    client = _wa_client(repo)
    p1, p2, p3, p4 = _patch_llms(AsyncMock(return_value=_plan()))
    with (
        p1,
        p2,
        p3,
        p4,
        patch(
            "be_orchestrator.agents.specialists.extract_receipt_multimodal",
            return_value=_kasir(),
        ),
        patch(
            "be_orchestrator.api.routes.send_wa_text",
            new=AsyncMock(return_value={"sent": True}),
        ),
    ):
        res = client.post(
            "/api/v1/webhooks/whatsapp",
            json={"sender": "081234567890", "message": "catat penjualan 5 kopi susu"},
        )
        assert res.status_code == 200

        tasks = client.get(f"/api/v1/businesses/{BUSINESS_ID}/tasks").json()
        assert tasks["count"] == 1
        task = tasks["tasks"][0]
        assert task["action"] == "create_transaction"
        assert task["status"] == "awaiting_approval"

    wa_messages = [m for m in repo.messages if m["session_id"] == "sess_wa_001"]
    assert [m["role"] for m in wa_messages] == ["user", "assistant"]
    assert wa_messages[0]["content"] == "catat penjualan 5 kopi susu"
    assert wa_messages[1]["content"].strip() != ""

    app.dependency_overrides.clear()


# ============================================================================
# SECTION 6 — AI RESILIENCE
# ============================================================================
def test_6_1_ambiguous_command_gets_explanation_not_data_change() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    plan = _plan(
        goal="Minta penjelasan",
        direct_reply="Maksud Anda mencatat pemasukan atau pengeluaran? Mohon sebutkan nominalnya.",
    )
    p1, p2, p3, p4 = _patch_llms(AsyncMock(return_value=plan))
    with p1, p2, p3, p4:
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "catat yang tadi"},
        )
    app.dependency_overrides.clear()

    assert res.status_code == 200
    body = res.json()
    assert body["steps"] == []
    assert body["final_reply"] == plan.direct_reply_if_no_agent
    assert repo.tasks == {}
    assert repo.transactions == []


def test_6_2_out_of_context_command_does_not_change_data() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    products_before = [dict(p) for p in repo.products]
    plan = _plan(
        goal="Di luar konteks usaha",
        direct_reply="Saya hanya bisa membantu operasional usaha Anda, seperti kas, stok, dan promo.",
    )
    p1, p2, p3, p4 = _patch_llms(AsyncMock(return_value=plan))
    with p1, p2, p3, p4:
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "buatkan puisi tentang laut"},
        )
    app.dependency_overrides.clear()

    assert res.status_code == 200
    assert res.json()["steps"] == []
    assert repo.products == products_before
    assert repo.transactions == []
    assert repo.stock_movements == []
    assert repo.tasks == {}


@pytest.mark.skip(
    reason="Pemahaman bahasa santai/campuran bergantung pada model LLM asli; butuh API key dan jaringan."
)
def test_6_3_casual_mixed_language_is_understood() -> None:
    ...


def test_6_4a_wa_ai_failure_returns_friendly_message() -> None:
    repo = _registered_repo()
    client = _wa_client(repo)
    send = AsyncMock(return_value={"sent": True})
    with (
        patch(
            "be_orchestrator.api.routes.run_orchestration",
            new=AsyncMock(side_effect=RuntimeError("Gemini API timeout after 30s")),
        ),
        patch("be_orchestrator.api.routes.send_wa_text", new=send),
    ):
        res = client.post(
            "/api/v1/webhooks/whatsapp",
            json={"sender": "081234567890", "message": "catat penjualan kopi"},
        )
    assert res.status_code == 200
    assert send.await_count == 1
    text = send.await_args.args[1]
    assert "Maaf" in text
    assert "kendala" in text

    app.dependency_overrides.clear()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "API web membalas 500 'Internal Server Error' tanpa pesan ramah berbahasa Indonesia. "
        "Pesan ramah hanya muncul di frontend (toast)."
    ),
)
def test_6_4b_web_ai_failure_returns_friendly_message() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app, raise_server_exceptions=False)
    p1, p2, p3, p4 = _patch_llms(AsyncMock(return_value=_plan()))
    with (
        p1,
        p2,
        p3,
        p4,
        patch(
            "be_orchestrator.agents.specialists.extract_receipt_multimodal",
            side_effect=TimeoutError("Gemini API timeout after 30s"),
        ),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "catat penjualan kopi 5 botol"},
        )
    app.dependency_overrides.clear()

    assert res.status_code >= 500
    assert "Maaf" in res.text or "kendala" in res.text


def test_6_5_two_commands_in_a_row_are_processed() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    plan_runner = AsyncMock(
        side_effect=[
            _plan(goal="Perintah pertama"),
            _plan(instruction="Catat penjualan kedua", goal="Perintah kedua"),
        ]
    )
    p1, p2, p3, p4 = _patch_llms(plan_runner)
    with (
        p1,
        p2,
        p3,
        p4,
        patch(
            "be_orchestrator.agents.specialists.extract_receipt_multimodal",
            return_value=_kasir(),
        ),
    ):
        first = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "catat penjualan kopi 5 botol"},
        )
        second = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "catat penjualan kopi 10 botol"},
        )
    app.dependency_overrides.clear()

    assert first.status_code == 200
    assert second.status_code == 200
    assert len(first.json()["steps"]) == 1
    assert len(second.json()["steps"]) == 1
    assert len(repo.tasks) == 2
    assert [m["role"] for m in repo.messages] == ["user", "assistant", "user", "assistant"]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Tidak ada penjagaan idempotensi: perintah yang sama dikirim dua kali dicatat "
        "sebagai dua transaksi terpisah."
    ),
)
def test_6_6_same_command_twice_does_not_create_duplicate_transaction() -> None:
    repo = FakeBusinessRepo(autonomy_mode="allow_all")
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(AsyncMock(return_value=_plan()))
    with (
        p1,
        p2,
        p3,
        p4,
        patch(
            "be_orchestrator.agents.specialists.extract_receipt_multimodal",
            return_value=_kasir(),
        ),
    ):
        payload = {"business_id": BUSINESS_ID, "message": "catat penjualan kopi 5 botol"}
        client.post("/api/v1/orchestrate", json=payload)
        client.post("/api/v1/orchestrate", json=payload)
    app.dependency_overrides.clear()

    assert len(repo.transactions) == 1
