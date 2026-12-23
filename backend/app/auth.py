"""Verify identity at the boundary; application roles are server-owned."""

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.config import get_settings, is_managed_runtime
from app.database import engine, retry_disconnect
from app.models import UserProfile

LOCAL_USER_ID = UUID("00000000-0000-4000-8000-000000000001")
bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class CurrentUser:
    id: UUID
    email: str
    role: str
    is_active: bool = True


@lru_cache(maxsize=4)
def jwks_client(url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(f"{url}/auth/v1/.well-known/jwks.json", lifespan=300, timeout=5)


def verify_token(token: str) -> dict:
    settings = get_settings()
    if not settings.supabase_url:
        raise HTTPException(503, detail={"code": "auth_not_configured"})
    try:
        key = jwks_client(settings.supabase_url).get_signing_key_from_jwt(token)
        return jwt.decode(token, key.key, algorithms=["ES256", "RS256"],
                          audience="authenticated", issuer=f"{settings.supabase_url}/auth/v1",
                          options={"require": ["exp", "sub", "iss", "aud"]})
    except jwt.PyJWKClientConnectionError as exc:
        raise HTTPException(503, detail={"code": "auth_unavailable"}) from exc
    except (jwt.PyJWTError, ValueError) as exc:
        raise HTTPException(401, detail={"code": "invalid_token"}, headers={"WWW-Authenticate": "Bearer"}) from exc


def get_current_user(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> CurrentUser:
    settings = get_settings()
    if settings.auth_mode == "disabled":
        if is_managed_runtime():
            raise HTTPException(503, detail={"code": "unsafe_auth_configuration"})
        claims = {"sub": str(LOCAL_USER_ID), "email": "local@localhost"}
    elif settings.auth_mode == "supabase":
        if not credentials or credentials.scheme.lower() != "bearer":
            raise HTTPException(401, detail={"code": "authentication_required"}, headers={"WWW-Authenticate": "Bearer"})
        claims = verify_token(credentials.credentials)
    else:
        raise HTTPException(503, detail={"code": "auth_not_configured"})
    try:
        user_id = UUID(claims["sub"])
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(401, detail={"code": "invalid_token"}) from exc
    return _profile(user_id, str(claims.get("email", ""))[:320], settings.auth_mode == "disabled")


@retry_disconnect
def _profile(user_id, email, local):
    with Session(engine.execution_options(isolation_level="AUTOCOMMIT")) as db:
        profile = db.scalar(insert(UserProfile).values(
            id=user_id, email=email,
            role="admin" if local else "user",
            is_active=True,
        ).on_conflict_do_update(
            index_elements=[UserProfile.id], set_={"email": UserProfile.email},
        ).returning(UserProfile))
        if not profile or not profile.is_active:
            raise HTTPException(403, detail={"code": "account_disabled"})
        return CurrentUser(profile.id, profile.email, profile.role)


def require_admin(user: Annotated[CurrentUser, Depends(get_current_user)]) -> CurrentUser:
    if user.role != "admin":
        raise HTTPException(403, detail={"code": "admin_required"})
    return user
