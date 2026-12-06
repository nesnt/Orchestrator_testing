from __future__ import annotations

from fastapi import Header, HTTPException

from be_orchestrator.config import get_settings
from be_orchestrator.db.supabase_client import (
    BusinessRepository,
    SupabaseConfigError,
    get_supabase_client,
)


def get_service_repo() -> BusinessRepository:
    """Service-role repository for server-to-server webhooks (ignores user Authorization header)."""
    try:
        client = get_supabase_client(user_jwt=None)
        return BusinessRepository(client, authenticated_user_id=None)
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def get_repo(authorization: str | None = Header(default=None)) -> BusinessRepository:
    settings = get_settings()
    user_jwt: str | None = None
    if authorization and authorization.lower().startswith("bearer "):
        user_jwt = authorization.split(" ", 1)[1].strip()

    try:
        client = get_supabase_client(user_jwt=user_jwt)
        authenticated_user_id: str | None = None
        if user_jwt:
            try:
                user_res = client.auth.get_user(user_jwt)
                if user_res and getattr(user_res, "user", None):
                    authenticated_user_id = user_res.user.id
            except Exception as exc:
                raise HTTPException(
                    status_code=401,
                    detail="Token autentikasi tidak valid atau sudah kedaluwarsa.",
                ) from exc
            if not authenticated_user_id:
                raise HTTPException(
                    status_code=401,
                    detail="Token autentikasi tidak valid.",
                )
        elif settings.app_env.strip().lower() == "production":
            raise HTTPException(
                status_code=401,
                detail="Header Authorization Bearer diperlukan di lingkungan production.",
            )

        return BusinessRepository(client, authenticated_user_id=authenticated_user_id)
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
