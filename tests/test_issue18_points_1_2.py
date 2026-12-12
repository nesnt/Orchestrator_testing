"""Verification tests for GitHub issue #18, sections 1 (Command Center) and 2 (Approval & Daftar Tugas).

Each test maps to one checklist bullet. Tests marked xfail document a bullet that
does not work yet: they assert the expected behavior and fail against the current code.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from be_orchestrator.api.deps import get_repo
from be_orchestrator.main import app
from be_orchestrator.schemas import (
    ExecutionPlan,
    ExtractedReceiptItem,
    GudangOutput,
    KasirExtraction,
    PlannedStep,
    StockMutationItem,
)
from test_orchestrator import FakeBusinessRepo

BUSINESS_ID = "dda7f77a-e926-47a8-ae30-18de86412633"


def _plan(agent_code: str = "kasir_agent", instruction: str = "Catat penjualan") -> ExecutionPlan:
    return ExecutionPlan(
        goal_summary="Uji perintah Command Center",
        steps=[
            PlannedStep(
                step_number=1,
                agent_code=agent_code,
                task_title="Uji tugas",
                instruction=instruction,
                reason="Verifikasi issue #18",
            )
        ],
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


class _ChatStub:
    def __init__(self, content: str = "Tim selesai. Draf siap ditinjau.") -> None:
        self.content = content

    async def ainvoke(self, messages: Any) -> Any:
        resp = MagicMock()
        resp.content = self.content
        return resp


def _structured_factory(plan: ExecutionPlan, agent_code: str, output: Any = None):
    def factory(schema_cls: Any, temperature: float = 0.1) -> Any:
        runner = MagicMock()
        if schema_cls is ExecutionPlan:
            runner.ainvoke = AsyncMock(return_value=plan)
        elif output is not None:
            runner.ainvoke = AsyncMock(return_value=output)
        return runner

    return factory


def _patch_llms(plan: ExecutionPlan, agent_code: str = "kasir_agent", output: Any = None):
    factory = _structured_factory(plan, agent_code, output)
    return (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=_ChatStub()),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=factory),
        patch("be_orchestrator.agents.specialists.get_chat_model", return_value=_ChatStub()),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=factory),
    )


# ============================================================================
# SECTION 1 — COMMAND CENTER
# ============================================================================
def test_1_1_text_message_gets_ai_reply() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Halo Bima, apa kabar?"},
        )
    app.dependency_overrides.clear()
    assert res.status_code == 200
    body = res.json()
    assert body["final_reply"].strip() != ""
    assert body["session_id"]


def test_1_2_jpg_and_png_receipt_images_accepted() -> None:
    for mime in ("image/jpeg", "image/png"):
        repo = FakeBusinessRepo()
        app.dependency_overrides[get_repo] = lambda: repo
        client = TestClient(app)
        p1, p2, p3, p4 = _patch_llms(_plan())
        with p1, p2, p3, p4, patch(
            "be_orchestrator.agents.specialists.extract_receipt_multimodal",
            return_value=_kasir(),
        ) as extract:
            res = client.post(
                "/api/v1/orchestrate",
                json={
                    "business_id": BUSINESS_ID,
                    "message": "Catat nota ini",
                    "receipt_image_base64": "ZmFrZS1pbWFnZQ==",
                    "receipt_mime_type": mime,
                },
            )
            assert res.status_code == 200, mime
            extract.assert_called_once()
            assert mime in extract.call_args.args
        app.dependency_overrides.clear()


@pytest.mark.xfail(strict=True, reason="Backend /orchestrate/upload accepts any file type; no JPG/PNG check.")
def test_1_3_non_image_file_upload_is_rejected() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        res = client.post(
            "/api/v1/orchestrate/upload",
            data={"business_id": BUSINESS_ID, "message": "Catat lampiran ini"},
            files={"receipt_file": ("catatan.txt", b"bukan gambar", "text/plain")},
        )
    app.dependency_overrides.clear()
    assert res.status_code == 415


@pytest.mark.xfail(strict=True, reason="Backend has no upload size limit; an oversized file is processed.")
def test_1_4_oversized_file_upload_is_rejected() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        res = client.post(
            "/api/v1/orchestrate/upload",
            data={"business_id": BUSINESS_ID, "message": "Catat lampiran besar"},
            files={"receipt_file": ("besar.jpg", b"0" * (12 * 1024 * 1024), "image/jpeg")},
        )
    app.dependency_overrides.clear()
    assert res.status_code == 413


@pytest.mark.xfail(strict=True, reason="Empty LLM reply is stored and returned as an empty string; no friendly fallback.")
def test_1_5_empty_ai_reply_shows_friendly_message() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    factory = _structured_factory(_plan(), "kasir_agent")
    with (
        patch("be_orchestrator.orchestrator.graph.get_chat_model", return_value=_ChatStub("")),
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=factory),
        patch("be_orchestrator.agents.specialists.get_structured_chat_model", side_effect=factory),
        patch(
            "be_orchestrator.agents.specialists.extract_receipt_multimodal",
            return_value=_kasir(),
        ),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan"},
        )
    app.dependency_overrides.clear()
    body = res.json()
    assert body["final_reply"].strip() != ""
    assert "maaf" in body["final_reply"].lower()


def test_1_5b_timeout_marks_task_failed_with_error_message() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app, raise_server_exceptions=False)
    factory = _structured_factory(_plan(), "kasir_agent")
    with (
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=factory),
        patch(
            "be_orchestrator.agents.specialists.extract_receipt_multimodal",
            side_effect=TimeoutError("Gemini API timeout after 30s"),
        ),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan kopi"},
        )
    app.dependency_overrides.clear()
    assert res.status_code >= 500
    task = repo.tasks["task_1"]
    assert task["status"] == "failed"
    assert "timeout" in (task.get("error_message") or "").lower()


def test_1_6_delegation_result_appears_in_chat_response() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan 5 kopi"},
        )
    app.dependency_overrides.clear()
    body = res.json()
    assert len(body["steps"]) == 1
    assert body["steps"][0]["agent_code"] == "kasir_agent"
    assert body["steps"][0]["summary"]
    if body["steps"][0]["status"] == "awaiting_approval":
        assert len(body["pending_approvals"]) == 1


def test_1_7_history_saved_per_session() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        first = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Pesan pertama", "session_id": "sess_uji"},
        ).json()
        second = client.post(
            "/api/v1/orchestrate",
            json={
                "business_id": BUSINESS_ID,
                "message": "Pesan kedua",
                "session_id": first["session_id"],
            },
        ).json()
    app.dependency_overrides.clear()
    assert first["session_id"] == second["session_id"] == "sess_uji"
    rows = repo.get_recent_chat_messages("sess_uji", limit=10)
    assert [r["role"] for r in rows] == ["user", "assistant", "user", "assistant"]
    assert rows[0]["content"] == "Pesan pertama"
    assert rows[2]["content"] == "Pesan kedua"


@pytest.mark.skip(reason="Needs the browser plus a live Supabase project; cannot be checked from the backend test suite.")
def test_1_8_history_survives_refresh_and_relogin() -> None:
    pass


# ============================================================================
# SECTION 2 — APPROVAL & DAFTAR TUGAS
# ============================================================================
def test_2_1_ask_first_returns_approval_before_action() -> None:
    repo = FakeBusinessRepo(autonomy_mode="ask_first")
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan 5 kopi"},
        )
    app.dependency_overrides.clear()
    body = res.json()
    assert body["steps"][0]["status"] == "awaiting_approval"
    assert body["steps"][0]["requires_approval"] is True
    assert len(body["pending_approvals"]) == 1
    assert body["pending_approvals"][0]["task_id"] == body["steps"][0]["task_id"]
    assert repo.transactions == []


def test_2_2_action_runs_only_after_approve() -> None:
    repo = FakeBusinessRepo(autonomy_mode="ask_first")
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        body = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan 5 kopi"},
        ).json()
        assert repo.transactions == []
        task_id = body["pending_approvals"][0]["task_id"]
        res = client.post(
            f"/api/v1/tasks/{task_id}/decide",
            json={"decision": "approve"},
        )
    app.dependency_overrides.clear()
    assert res.status_code == 200
    assert res.json()["task"]["status"] == "completed"
    assert len(repo.transactions) == 1
    assert repo.transactions[0]["amount"] == 110000


def test_2_3_reject_cancels_action_without_data_change() -> None:
    repo = FakeBusinessRepo(autonomy_mode="ask_first")
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        body = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan 5 kopi"},
        ).json()
        task_id = body["pending_approvals"][0]["task_id"]
        res = client.post(
            f"/api/v1/tasks/{task_id}/decide",
            json={"decision": "reject", "note": "Nominal salah"},
        )
    app.dependency_overrides.clear()
    assert res.status_code == 200
    task = res.json()["task"]
    assert task["status"] == "rejected"
    assert task["payload"]["approval_note"] == "Nominal salah"
    assert repo.transactions == []


def test_2_4_allow_all_runs_without_approval() -> None:
    repo = FakeBusinessRepo(autonomy_mode="allow_all")
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        res = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan 5 kopi"},
        )
    app.dependency_overrides.clear()
    body = res.json()
    assert body["pending_approvals"] == []
    assert body["steps"][0]["status"] == "completed"
    assert len(repo.transactions) == 1


class _StatusTrackingRepo(FakeBusinessRepo):
    def __init__(self, autonomy_mode: str = "ask_first") -> None:
        super().__init__(autonomy_mode=autonomy_mode)
        self.created_statuses: list[str] = []
        self.updated_statuses: list[str] = []

    def create_agent_task(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        row = super().create_agent_task(*args, **kwargs)
        self.created_statuses.append(row["status"])
        return row

    def update_agent_task(self, task_id: str, status: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        row = super().update_agent_task(task_id, status, *args, **kwargs)
        self.updated_statuses.append(status)
        return row


def test_2_5_task_status_moves_from_waiting_to_done() -> None:
    repo = _StatusTrackingRepo(autonomy_mode="ask_first")
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        body = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan 5 kopi"},
        ).json()
        task_id = body["pending_approvals"][0]["task_id"]
        assert repo.tasks[task_id]["status"] == "awaiting_approval"
        client.post(f"/api/v1/tasks/{task_id}/decide", json={"decision": "approve"})
    app.dependency_overrides.clear()
    assert repo.created_statuses == ["in_progress"]
    assert repo.updated_statuses == ["awaiting_approval", "completed"]
    assert repo.tasks[task_id]["status"] == "completed"


def test_2_5b_allow_all_task_starts_in_progress_then_completes() -> None:
    repo = _StatusTrackingRepo(autonomy_mode="allow_all")
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan 5 kopi"},
        )
    app.dependency_overrides.clear()
    assert repo.created_statuses == ["in_progress"]
    assert repo.updated_statuses == ["completed"]
    assert repo.tasks["task_1"]["status"] == "completed"


def test_2_6_double_approve_does_not_duplicate_action() -> None:
    repo = FakeBusinessRepo(autonomy_mode="ask_first")
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)
    p1, p2, p3, p4 = _patch_llms(_plan())
    with p1, p2, p3, p4, patch(
        "be_orchestrator.agents.specialists.extract_receipt_multimodal",
        return_value=_kasir(),
    ):
        body = client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan 5 kopi"},
        ).json()
        task_id = body["pending_approvals"][0]["task_id"]
        first = client.post(f"/api/v1/tasks/{task_id}/decide", json={"decision": "approve"})
        second = client.post(f"/api/v1/tasks/{task_id}/decide", json={"decision": "approve"})
    app.dependency_overrides.clear()
    assert first.status_code == 200
    assert second.status_code == 400
    assert len(repo.transactions) == 1


def test_2_7_failed_task_shows_clear_status() -> None:
    repo = FakeBusinessRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app, raise_server_exceptions=False)
    factory = _structured_factory(_plan(), "kasir_agent")
    with (
        patch("be_orchestrator.orchestrator.graph.get_structured_chat_model", side_effect=factory),
        patch(
            "be_orchestrator.agents.specialists.extract_receipt_multimodal",
            side_effect=TimeoutError("Gemini API timeout after 30s"),
        ),
    ):
        client.post(
            "/api/v1/orchestrate",
            json={"business_id": BUSINESS_ID, "message": "Catat penjualan"},
        )
        res = client.get(f"/api/v1/businesses/{BUSINESS_ID}/tasks", params={"status": "failed"})
    app.dependency_overrides.clear()
    assert res.status_code == 200
    rows = res.json()["tasks"]
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert rows[0]["error_message"]
