from __future__ import annotations

from fastapi import Header, HTTPException

from be_orchestrator.db.supabase_client import (
    BusinessRepository,
    SupabaseConfigError,
    get_supabase_client,
)


def get_repo(authorization: str | None = Header(default=None)) -> BusinessRepository:
    user_jwt: str | None = None
    if authorization and authorization.lower().startswith("bearer "):
        user_jwt = authorization.split(" ", 1)[1].strip()
    try:
        client = get_supabase_client(user_jwt=user_jwt)
        return BusinessRepository(client)
    except SupabaseConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
