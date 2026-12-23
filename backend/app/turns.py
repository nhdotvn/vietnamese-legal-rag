"""Durable request deduplication and admission, serialized across API instances."""

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from fastapi import HTTPException
from sqlalchemy import func, select, true, text, update
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import retry_disconnect
from app.conversation_store import ConversationStore, MessageRecord
from app.models import ChatTurnRequest, ConversationSession


@dataclass(frozen=True)
class Admission:
    turn_id: UUID
    response: dict | None = None
    http_status: int = 200
    user_message: MessageRecord | None = None


def admit(engine, owner_id: UUID, session_id: UUID, payload) -> Admission:
    return _admit(engine, owner_id, session_id, payload, payload.client_request_id or uuid4())


@retry_disconnect
def _admit(engine, owner_id, session_id, payload, request_id):
    settings = get_settings()
    now = datetime.now(timezone.utc)
    # Revision is part of the request: replaying a key with changed input is invalid.
    digest = hashlib.sha256(payload.model_dump_json(exclude={"client_request_id"}).encode()).hexdigest()
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    with Session(engine) as db, db.begin():
        # Shared admission lock keeps quota reservation atomic at demo scale.
        db.execute(text("SELECT pg_advisory_xact_lock(9348513)"))
        turn = ChatTurnRequest
        owned = turn.owner_id == owner_id
        today = turn.created_at >= day
        minute = turn.created_at >= now - timedelta(minutes=1)
        running = owned & (turn.status == "running") & (turn.expires_at > now)
        quota = select(
            func.count().filter(running).label("active"),
            func.count().filter(owned & minute).label("recent"),
            func.count().filter(owned & today).label("daily"),
            func.count().filter(today).label("total"),
            func.coalesce(func.sum(turn.reserved_tokens).filter(today), 0).label("reserved"),
        ).where(today | minute | running).subquery()
        # Read after acquiring the advisory lock so the snapshot includes prior admissions.
        record = db.execute(select(ConversationSession.revision, turn, quota)
            .select_from(ConversationSession)
            .outerjoin(turn, (turn.session_id == ConversationSession.id) &
                       (turn.client_request_id == request_id))
            .join(quota, true())
            .where(ConversationSession.id == session_id, ConversationSession.owner_id == owner_id)
            .with_for_update(of=ConversationSession)).one_or_none()
        if record is None:
            raise HTTPException(404, detail={"code": "session_not_found"})
        revision, previous, active, recent, daily, total, reserved = record
        if previous:
            if previous.payload_sha256 != digest:
                raise HTTPException(409, detail={"code": "idempotency_key_conflict"})
            if previous.status == "running":
                raise HTTPException(409, detail={"code": "turn_in_progress", "turn_id": str(previous.id)}, headers={"Retry-After": "5"})
            return Admission(previous.id, previous.response, previous.http_status or 503)
        if revision != payload.expected_revision:
            raise HTTPException(409, detail={"code": "session_revision_conflict"})
        if active:
            raise HTTPException(429, detail={"code": "active_turn_limit"}, headers={"Retry-After": "5"})
        if recent >= settings.requests_per_minute:
            raise HTTPException(429, detail={"code": "rate_limit_exceeded"}, headers={"Retry-After": "60"})
        if daily >= settings.requests_per_day:
            raise HTTPException(429, detail={"code": "daily_quota_exceeded"}, headers={"Retry-After": "3600"})
        if total >= settings.global_requests_per_day or reserved + settings.token_reservation > settings.global_tokens_per_day:
            raise HTTPException(429, detail={"code": "global_budget_exhausted"}, headers={"Retry-After": "3600"})
        row = ChatTurnRequest(
            id=uuid4(), owner_id=owner_id, session_id=session_id,
            client_request_id=request_id, payload_sha256=digest, status="running",
            reserved_tokens=settings.token_reservation,
            expires_at=now+timedelta(seconds=settings.turn_timeout + 30),
        )
        db.add(row)
        db.flush()
        message, _ = ConversationStore(engine, owner_id=owner_id).append_in_transaction(
            db, session_id, "user", payload.content, turn_id=row.id,
            expected_revision=payload.expected_revision,
        )
        return Admission(row.id, user_message=message)


@retry_disconnect
def finish(engine, turn_id: UUID, response: dict, http_status: int) -> None:
    with Session(engine) as db, db.begin():
        if not finish_in_transaction(db, turn_id, response, http_status):
            db.execute(update(ChatTurnRequest).where(
                ChatTurnRequest.id == turn_id, ChatTurnRequest.status == "running",
                ChatTurnRequest.session_id.is_(None),
            ).values(status="failed", http_status=410, response={"detail": {"code": "session_deleted"}}))


def finish_in_transaction(db, turn_id, response, http_status) -> bool:
    prompt, completion = response.get("prompt_tokens"), response.get("completion_tokens")
    values = {"status": "completed" if http_status < 400 else "failed", "response": response,
              "http_status": http_status, "prompt_tokens": prompt, "completion_tokens": completion}
    # Unknown usage keeps the conservative reservation; it is never treated as free.
    if isinstance(prompt, int) and isinstance(completion, int):
        values["reserved_tokens"] = max(prompt + completion, 0)
    result = db.execute(update(ChatTurnRequest).where(
        ChatTurnRequest.id == turn_id, ChatTurnRequest.status == "running",
        ChatTurnRequest.session_id.is_not(None),
    ).values(**values))
    return result.rowcount == 1


def expire_abandoned(engine) -> int:
    with Session(engine) as db, db.begin():
        result = db.execute(update(ChatTurnRequest).where(
            ChatTurnRequest.status == "running", ChatTurnRequest.expires_at < datetime.now(timezone.utc),
        ).values(status="failed", http_status=503, response={"detail": {"code": "turn_interrupted"}}))
        return result.rowcount


def prune_responses(engine, days: int = 14) -> int:
    """Retain quota/idempotency metadata; conversation history is stored separately."""
    with Session(engine) as db, db.begin():
        result = db.execute(update(ChatTurnRequest).where(
            ChatTurnRequest.created_at < datetime.now(timezone.utc)-timedelta(days=days),
            ChatTurnRequest.status != "running", ChatTurnRequest.http_status != 410,
        ).values(status="failed", http_status=410, response={"detail": {"code": "turn_result_expired"}}))
        return result.rowcount
