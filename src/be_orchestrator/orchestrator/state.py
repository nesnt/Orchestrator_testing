from __future__ import annotations

from typing import Any, TypedDict


class OrchestratorState(TypedDict):
    run_id: str
    business_id: str
    session_id: str
    business_info: dict[str, Any]
    preferences: dict[str, Any]
    business_problems: list[dict[str, Any]]
    work_hours_note: str
    # agent_code -> metadata row dari public.agents
    active_agents: dict[str, dict[str, Any]]
    user_message: str
    chat_history: str
    origin_message_id: int | None
    receipt_image_b64: str | None
    receipt_mime_type: str
    goal_summary: str
    direct_reply: str | None
    plan_steps: list[dict[str, Any]]
    current_step_idx: int
    step_results: list[dict[str, Any]]
    pending_approvals: list[dict[str, Any]]
    final_reply: str
