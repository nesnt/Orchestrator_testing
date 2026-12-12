from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from be_orchestrator.api.deps import get_repo
from be_orchestrator.main import app
from be_orchestrator.services.daily_report import process_due_daily_reports


class StubArchiveSettingsRepo:
    def __init__(self) -> None:
        self.business_id = "bbb11d0a-19fa-497f-b27e-5073a53f521b"
        self.preferences: dict[str, Any] = {
            "autonomy_mode": "ask_first",
            "tone": "friendly",
            "work_start": "08:00",
            "work_end": "17:00",
        }
        self.whatsapp_connection: dict[str, Any] | None = {
            "provider": "fonnte",
            "phone_number": "085147635103",
            "status": "pending",
            "connected_at": None,
            "last_checked_at": None,
        }
        self.report_schedule: dict[str, Any] = {
            "id": "sched_1",
            "business_id": self.business_id,
            "is_active": True,
            "send_time": "00:00",
        }
        self.problem_options = [
            {"id": 1, "code": "bookkeeping", "label": "Pembukuan keuangan berantakan", "sort_order": 1},
            {"id": 2, "code": "stock", "label": "Sulit memantau stok", "sort_order": 2},
            {"id": 6, "code": "other", "label": "Lainnya", "sort_order": 9},
        ]
        self.problems: list[dict[str, Any]] = [
            {"problem_id": 1, "code": "bookkeeping", "label": "Pembukuan keuangan berantakan", "note": None}
        ]
        self.generated_contents: list[dict[str, Any]] = [
            {
                "id": "cnt_img_1",
                "business_id": self.business_id,
                "agent_id": 2,
                "task_id": None,
                "type": "image",
                "title": "Poster: PROMO NGOPI PAGI",
                "body": "/assets/poster_test_delete.svg",
                "file_id": None,
                "created_at": "2026-12-05T09:00:00Z",
                "agent": {"id": 2, "code": "copywriter_agent", "name": "Agen Copywriter", "character_color": "#EC4899"},
                "file": None,
            },
            {
                "id": "cnt_rep_1",
                "business_id": self.business_id,
                "agent_id": 5,
                "task_id": None,
                "type": "report",
                "title": "Laporan Keuangan Mingguan",
                "body": "# Ringkasan\nOmzet naik 15%.",
                "file_id": None,
                "created_at": "2026-12-04T18:00:00Z",
                "agent": {"id": 5, "code": "akuntan_agent", "name": "Agen Akuntan", "character_color": "#6366F1"},
                "file": None,
            },
        ]
        self.transactions: list[dict[str, Any]] = [
            {
                "type": "income",
                "amount": 250000,
                "description": "Penjualan Kopi Susu",
                "transaction_date": datetime.now(timezone.utc).date().isoformat(),
                "transaction_categories": {"name": "Penjualan"},
            }
        ]
        self.products: list[dict[str, Any]] = [
            {
                "id": "prod_1",
                "name": "Gula Aren Cair",
                "sku": "GA-01",
                "unit": "botol",
                "price": 35000,
                "cost_price": 20000,
                "stock_qty": 2,
                "min_stock": 5,
                "is_low_stock": True,
            }
        ]

    def resolve_business_id(self, requested_business_id: str | None = None) -> str:
        return requested_business_id or self.business_id

    def get_business_context(self, business_id: str) -> dict[str, Any]:
        return {
            "business": {"id": business_id, "name": "Toko Demo 3UMKM", "timezone": "Asia/Jakarta"},
            "preferences": self.preferences,
            "problems": self.problems,
            "report_schedule": self.report_schedule,
            "whatsapp_connection": self.whatsapp_connection,
            "agents": [
                {"id": 5, "code": "akuntan_agent", "name": "Agen Akuntan", "room_node": "Room_Finance", "is_active": True, "is_available": True}
            ],
            "active_agents": [],
        }

    def get_settings_bundle(self, business_id: str) -> dict[str, Any]:
        ctx = self.get_business_context(business_id)
        return {
            "business_id": business_id,
            "timezone": "Asia/Jakarta",
            "preferences": ctx["preferences"],
            "report_schedule": ctx["report_schedule"],
            "whatsapp_connection": ctx["whatsapp_connection"],
            "problems": ctx["problems"],
            "problem_options": self.problem_options,
        }

    def update_preferences(
        self,
        business_id: str,
        autonomy_mode: str | None = None,
        tone: str | None = None,
        work_start: str | None = None,
        work_end: str | None = None,
    ) -> dict[str, Any]:
        if autonomy_mode is not None:
            self.preferences["autonomy_mode"] = autonomy_mode
        if tone is not None:
            self.preferences["tone"] = tone
        if work_start is not None:
            self.preferences["work_start"] = work_start
        if work_end is not None:
            self.preferences["work_end"] = work_end
        return dict(self.preferences)

    def disconnect_whatsapp(self, business_id: str) -> dict[str, Any]:
        assert self.whatsapp_connection is not None
        self.whatsapp_connection["status"] = "disconnected"
        self.whatsapp_connection["last_checked_at"] = datetime.now(timezone.utc).isoformat()
        return dict(self.whatsapp_connection)

    def upsert_whatsapp_connection(
        self,
        business_id: str,
        phone_number: str,
        provider: str = "fonnte",
        status: str = "pending",
    ) -> dict[str, Any]:
        self.whatsapp_connection = {
            "provider": provider,
            "phone_number": phone_number.strip(),
            "status": status,
            "connected_at": datetime.now(timezone.utc).isoformat() if status == "connected" else None,
            "last_checked_at": datetime.now(timezone.utc).isoformat(),
        }
        return dict(self.whatsapp_connection)

    def get_whatsapp_connection(self, business_id: str) -> dict[str, Any] | None:
        return dict(self.whatsapp_connection) if self.whatsapp_connection else None

    def upsert_report_schedule(
        self, business_id: str, is_active: bool, send_time: str
    ) -> dict[str, Any]:
        self.report_schedule["is_active"] = is_active
        self.report_schedule["send_time"] = send_time
        return dict(self.report_schedule)

    def update_business_problems(
        self, business_id: str, problem_codes: list[str], other_note: str | None = None
    ) -> list[dict[str, Any]]:
        code_map = {o["code"]: o for o in self.problem_options}
        self.problems = [
            {
                "problem_id": code_map[c]["id"],
                "code": c,
                "label": code_map[c]["label"],
                "note": other_note if c == "other" else None,
            }
            for c in problem_codes
            if c in code_map
        ]
        return list(self.problems)

    def get_recent_transactions(self, business_id: str, days: int = 30) -> list[dict[str, Any]]:
        return list(self.transactions)

    def get_products(self, business_id: str) -> list[dict[str, Any]]:
        return list(self.products)

    def save_generated_content(
        self,
        business_id: str,
        agent_id: int | None,
        task_id: str | None,
        content_type: str,
        title: str,
        body: str,
    ) -> dict[str, Any]:
        row = {
            "id": f"cnt_gen_{len(self.generated_contents) + 1}",
            "business_id": business_id,
            "agent_id": agent_id,
            "task_id": task_id,
            "type": content_type,
            "title": title,
            "body": body,
            "file_id": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "agent": {"id": 5, "code": "akuntan_agent", "name": "Agen Akuntan", "character_color": "#6366F1"},
            "file": None,
        }
        self.generated_contents.insert(0, row)
        return row

    def list_active_report_schedules(self) -> list[dict[str, Any]]:
        if not self.report_schedule["is_active"]:
            return []
        return [
            {
                **self.report_schedule,
                "businesses": {"id": self.business_id, "name": "Toko Demo 3UMKM", "timezone": "Asia/Jakarta"},
            }
        ]

    def has_daily_report_with_title_prefix(self, business_id: str, title_prefix: str) -> bool:
        return any(
            item["type"] == "report" and (item.get("title") or "").startswith(title_prefix)
            for item in self.generated_contents
        )

    def update_agent_live_status(self, *args: Any, **kwargs: Any) -> None:
        return None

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
        rows = list(self.generated_contents)
        if content_type and content_type != "all":
            rows = [r for r in rows if r["type"] == content_type]
        if specific_date:
            rows = [r for r in rows if str(r["created_at"]).startswith(specific_date)]
        if search:
            kw = search.lower()
            rows = [
                r
                for r in rows
                if kw in (r.get("title") or "").lower()
                or kw in (r.get("body") or "").lower()
            ]
        return {"total": len(rows), "items": rows[offset : offset + limit]}

    def get_generated_content_item(self, business_id: str, content_id: str) -> dict[str, Any]:
        for r in self.generated_contents:
            if r["id"] == content_id:
                return r
        raise ValueError("Item arsip tidak ditemukan")

    def delete_generated_content(
        self,
        business_id: str,
        content_id: str,
        assets_dir: Path = Path("generated_assets"),
    ) -> dict[str, Any]:
        item = self.get_generated_content_item(business_id, content_id)
        self.generated_contents = [r for r in self.generated_contents if r["id"] != content_id]
        asset_deleted = False
        body = (item.get("body") or "").strip()
        if item.get("type") == "image" and body.startswith("/assets/"):
            rel_name = body[len("/assets/") :].split("?")[0].strip()
            if rel_name and "/" not in rel_name and "\\" not in rel_name:
                target_path = (assets_dir / rel_name).resolve()
                if target_path.parent == assets_dir.resolve() and target_path.is_file():
                    target_path.unlink(missing_ok=True)
                    asset_deleted = True
        return {"deleted_id": content_id, "asset_deleted": asset_deleted}


def test_settings_endpoints_f39_f40_f41_f43() -> None:
    repo = StubArchiveSettingsRepo()
    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)

    res_bundle = client.get(f"/api/v1/businesses/{repo.business_id}/settings")
    assert res_bundle.status_code == 200
    bundle = res_bundle.json()
    assert bundle["preferences"]["work_start"] == "08:00"
    assert "whitelist" not in bundle

    # F-40: update preferences incl. work_start / work_end
    res_pref = client.patch(
        f"/api/v1/businesses/{repo.business_id}/preferences",
        json={
            "autonomy_mode": "allow_all",
            "tone": "casual",
            "work_start": "09:00",
            "work_end": "21:00",
        },
    )
    assert res_pref.status_code == 200
    assert res_pref.json()["preferences"]["work_end"] == "21:00"

    # Reject inverted work hours (work_start >= work_end)
    res_bad_hours = client.patch(
        f"/api/v1/businesses/{repo.business_id}/preferences",
        json={"work_start": "18:00", "work_end": "02:00"},
    )
    assert res_bad_hours.status_code == 422

    # F-39 / F-42: centralized WA bot connect, test, disconnect
    with patch("be_orchestrator.integrations.whatsapp.get_settings") as mock_wa_settings:
        mock_wa_settings.return_value.wa_api_token = ""
        mock_wa_settings.return_value.wa_provider = "fonnte"
        res_wa = client.post(
            f"/api/v1/businesses/{repo.business_id}/whatsapp/connect",
            json={"phone_number": "081234567890", "provider": "fonnte"},
        )
        assert res_wa.status_code == 200
        assert res_wa.json()["connection"]["status"] == "pending"
        assert res_wa.json()["delivery"]["simulated"] is True

        res_test = client.post(
            f"/api/v1/businesses/{repo.business_id}/whatsapp/test",
            json={},
        )
        assert res_test.status_code == 200
        assert res_test.json()["phone_number"] == "6281234567890"

    res_disc = client.delete(f"/api/v1/businesses/{repo.business_id}/whatsapp/disconnect")
    assert res_disc.status_code == 200
    assert res_disc.json()["connection"]["status"] == "disconnected"

    # F-41: update report schedule & trigger daily report
    res_sched = client.put(
        f"/api/v1/businesses/{repo.business_id}/report-schedule",
        json={"is_active": True, "send_time": "00:00"},
    )
    assert res_sched.status_code == 200
    assert res_sched.json()["report_schedule"]["is_active"] is True

    with patch("be_orchestrator.services.daily_report.get_settings") as mock_settings:
        mock_settings.return_value.gemini_api_key = ""
        mock_settings.return_value.wa_api_token = ""
        res_run = client.post(f"/api/v1/businesses/{repo.business_id}/reports/daily/run")
        assert res_run.status_code == 200
        run_body = res_run.json()
        assert run_body["metrics"]["income_today"] == 250000
        assert run_body["metrics"]["low_stock_count"] == 1
        assert run_body["content"]["type"] == "report"

    # Scheduler idempotency: running process_due_daily_reports second time skips already-sent date
    with patch("be_orchestrator.services.daily_report.get_settings") as mock_settings:
        mock_settings.return_value.gemini_api_key = ""
        mock_settings.return_value.wa_api_token = ""
        second_run = asyncio.run(process_due_daily_reports(repo))  # type: ignore[arg-type]
        assert second_run == []

    # F-43: update priority problems
    res_prob = client.put(
        f"/api/v1/businesses/{repo.business_id}/problems",
        json={"problems": ["stock", "other"], "other_note": "Susah kontrol kasbon"},
    )
    assert res_prob.status_code == 200
    probs = res_prob.json()["problems"]
    assert any(p["code"] == "other" and p["note"] == "Susah kontrol kasbon" for p in probs)

    app.dependency_overrides.clear()


def test_archives_endpoints_f30_f31_f32(tmp_path: Path) -> None:
    repo = StubArchiveSettingsRepo()
    fake_svg = tmp_path / "poster_test_delete.svg"
    fake_svg.write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")

    app.dependency_overrides[get_repo] = lambda: repo
    client = TestClient(app)

    # F-30 & F-31: list + filter type + specific_date
    res_all = client.get(f"/api/v1/businesses/{repo.business_id}/archives")
    assert res_all.status_code == 200
    assert res_all.json()["total"] == 2

    res_img = client.get(
        f"/api/v1/businesses/{repo.business_id}/archives",
        params={"content_type": "image", "specific_date": "2026-12-05"},
    )
    assert res_img.status_code == 200
    assert res_img.json()["total"] == 1
    assert res_img.json()["items"][0]["id"] == "cnt_img_1"

    # F-32: download report as clean .txt attachment & image from tmp_path
    res_dl_txt = client.get(f"/api/v1/businesses/{repo.business_id}/archives/cnt_rep_1/download")
    assert res_dl_txt.status_code == 200
    assert "attachment;" in res_dl_txt.headers["content-disposition"]
    assert res_dl_txt.headers["content-disposition"].endswith('.txt"')

    with patch("be_orchestrator.api.routes.ASSETS_DIR", tmp_path):
        res_dl_img = client.get(f"/api/v1/businesses/{repo.business_id}/archives/cnt_img_1/download")
        assert res_dl_img.status_code == 200
        assert "<svg" in res_dl_img.text

        res_del = client.delete(f"/api/v1/businesses/{repo.business_id}/archives/cnt_img_1")
        assert res_del.status_code == 200
        assert res_del.json()["asset_deleted"] is True
        assert not fake_svg.exists()

    app.dependency_overrides.clear()
