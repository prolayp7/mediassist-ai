from __future__ import annotations

from fastapi import APIRouter, Depends

from app.security.internal_auth import (
    AuthenticatedInternalContext,
    internal_identity_dependency,
)


router = APIRouter(prefix="/internal/v1")


@router.post("/auth-check")
async def auth_check(
    identity: AuthenticatedInternalContext = internal_identity_dependency,
) -> dict:
    return {
        "success": True,
        "data": {
            "subject": identity.subject,
            "scopes": list(identity.scopes),
        },
    }
