"""Account administration and immutable application audit records."""

import os
from dataclasses import asdict
from typing import Annotated, Literal
from uuid import UUID

import httpx
import jwt
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.auth import CurrentUser, get_current_user, require_admin
from app.config import get_settings
from app.database import engine
from app.models import AuditEvent, LegalChunk, LegalDocument, UserProfile

router = APIRouter()


def audit(db: Session, actor: UUID, action: str, target, **details) -> None:
    db.add(AuditEvent(actor_id=actor, action=action, target_id=str(target), details=details))


@router.get("/auth/config")
def auth_config():
    settings = get_settings()
    if settings.auth_mode == "disabled":
        return {"mode": "disabled", "url": "", "publishable_key": ""}
    key = settings.supabase_publishable_key
    if key.startswith("sb_secret_") or (key and key == os.getenv("SUPABASE_SECRET_KEY")):
        raise HTTPException(503, detail={"code": "invalid_publishable_key_configuration"})
    if key.count(".") == 2:
        try:
            # Config classification only: this decode never authorizes a user.
            if jwt.decode(key, options={"verify_signature": False}).get("role") == "service_role":
                raise HTTPException(503, detail={"code": "invalid_publishable_key_configuration"})
        except jwt.PyJWTError:
            raise HTTPException(503, detail={"code": "invalid_publishable_key_configuration"}) from None
    return {"mode": settings.auth_mode, "url": settings.supabase_url,
            "publishable_key": key}


@router.get("/me")
def me(user: Annotated[CurrentUser, Depends(get_current_user)]):
    return asdict(user)


class CreateUser(BaseModel):
    email: str = Field(min_length=3, max_length=320, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    password: str | None = Field(default=None, min_length=12, max_length=128)


class UpdateUser(BaseModel):
    role: Literal["admin", "user"] | None = None
    is_active: bool | None = None


def profile_out(row):
    return {"id": row.id, "email": row.email, "role": row.role,
            "is_active": row.is_active, "created_at": row.created_at}


@router.get("/admin/users")
def list_users(user: Annotated[CurrentUser, Depends(require_admin)], limit: int = Query(100, ge=1, le=200)):
    with Session(engine) as db:
        return [profile_out(row) for row in db.scalars(select(UserProfile).order_by(UserProfile.created_at.desc()).limit(limit))]


@router.post("/admin/users", status_code=201)
def create_user(payload: CreateUser, user: Annotated[CurrentUser, Depends(require_admin)]):
    settings = get_settings()
    secret = os.getenv("SUPABASE_SECRET_KEY")
    if not settings.supabase_url or not secret:
        raise HTTPException(503, detail={"code": "admin_auth_not_configured"})
    path = "/auth/v1/admin/users" if payload.password else "/auth/v1/invite"
    body = {"email": payload.email}
    if payload.password:
        body.update(password=payload.password, email_confirm=True)
    try:
        with httpx.Client(timeout=10) as client:
            response = client.post(settings.supabase_url + path, json=body,
                                   headers={"apikey": secret, "Authorization": f"Bearer {secret}"})
        if not response.is_success:
            raise HTTPException(409 if response.status_code in {400, 422} else 502,
                                detail={"code": "account_creation_failed"})
        data = response.json()
        remote = data.get("user", data)
        created_id = UUID(remote["id"])
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise HTTPException(502, detail={"code": "auth_provider_unavailable"}) from exc
    with Session(engine) as db, db.begin():
        db.execute(insert(UserProfile).values(id=created_id, email=payload.email, role="user", is_active=True).on_conflict_do_nothing())
        audit(db, user.id, "user.created", created_id)
        return profile_out(db.get(UserProfile, created_id))


@router.patch("/admin/users/{user_id}")
def update_user(user_id: UUID, payload: UpdateUser, actor: Annotated[CurrentUser, Depends(require_admin)]):
    with Session(engine) as db, db.begin():
        # Serialize demotions/disable operations to protect the last active admin.
        db.execute(text("SELECT pg_advisory_xact_lock(9348512)"))
        row = db.get(UserProfile, user_id, with_for_update=True)
        if row is None:
            raise HTTPException(404, detail={"code": "user_not_found"})
        role = payload.role if payload.role is not None else row.role
        active = payload.is_active if payload.is_active is not None else row.is_active
        if row.role == "admin" and row.is_active and (role != "admin" or not active):
            count = db.scalar(select(func.count()).select_from(UserProfile).where(UserProfile.role == "admin", UserProfile.is_active.is_(True)))
            if count <= 1:
                raise HTTPException(409, detail={"code": "last_admin_required"})
        before = {"role": row.role, "is_active": row.is_active}
        row.role, row.is_active = role, active
        audit(db, actor.id, "user.updated", user_id, before=before, after={"role": role, "is_active": active})
        db.flush()
        return profile_out(row)


@router.get("/admin/audit-events")
def audit_events(user: Annotated[CurrentUser, Depends(require_admin)], limit: int = Query(50, ge=1, le=200)):
    with Session(engine) as db:
        return [{"id": row.id, "actor_id": row.actor_id, "action": row.action,
                 "target_id": row.target_id, "details": row.details, "created_at": row.created_at}
                for row in db.scalars(select(AuditEvent).order_by(AuditEvent.created_at.desc()).limit(limit))]


@router.get("/documents")
def documents(user: Annotated[CurrentUser, Depends(get_current_user)], limit: int = Query(100, ge=1, le=200)):
    statement = select(LegalDocument).order_by(LegalDocument.created_at.desc()).limit(limit)
    if user.role != "admin":
        statement = statement.where(LegalDocument.ingestion_status == "ready")
    with Session(engine) as db:
        return [{"id": row.id, "title": row.title, "document_number": row.document_number,
                 **row.validity_fields(), "status": row.ingestion_status, "source_sha256": row.source_sha256,
                 "created_at": row.created_at} for row in db.scalars(statement)]


@router.get("/evidence/{chunk_id}")
def evidence_source(chunk_id: UUID, user: Annotated[CurrentUser, Depends(get_current_user)]):
    with Session(engine) as db:
        row = db.execute(select(LegalChunk, LegalDocument).join(
            LegalDocument, LegalDocument.id == LegalChunk.document_id,
        ).where(LegalChunk.id == chunk_id, LegalChunk.parent_id.is_not(None),
                LegalDocument.ingestion_status == "ready")).first()
        if row is None:
            raise HTTPException(404, detail={"code": "source_not_available"})
        chunk, document = row
        return {"chunk_id": chunk.id, "document_title": document.title,
                "document_number": document.document_number, "citation_label": chunk.citation_label,
                "page_start": chunk.page_start, "page_end": chunk.page_end, "text": chunk.content}
