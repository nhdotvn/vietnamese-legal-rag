"""Durable per-session conversation history and bounded memory context."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Sequence
from uuid import UUID

from sqlalchemy import delete, insert, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.database import retry_disconnect
from app.models import (
    ConversationFact,
    ConversationMessage,
    ConversationSession,
)


MessageRole = Literal["user", "assistant"]
FactStatus = Literal[
    "active",
    "conflict_pending",
    "superseded",
    "rejected",
]

DEFAULT_MEMORY_BUDGET = 8_000
MAX_MESSAGE_LENGTH = 30_000
MAX_SUMMARY_LENGTH = 8_000
MAX_MEMORY_SCAN = 200

_STOP_WORDS = {
    "ai",
    "anh",
    "ban",
    "bao",
    "bi",
    "co",
    "cua",
    "cho",
    "do",
    "duoc",
    "gi",
    "hay",
    "la",
    "mot",
    "nao",
    "nay",
    "nguoi",
    "nhu",
    "o",
    "the",
    "thanh",
    "toi",
    "trong",
    "tu",
    "va",
    "ve",
    "voi",
}


class SessionNotFoundError(LookupError):
    pass


class MessageNotFoundError(LookupError):
    pass


class FactNotFoundError(LookupError):
    pass


class SessionRevisionConflictError(RuntimeError):
    pass


class FactConflictResolutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class SessionRecord:
    id: UUID
    title: str | None
    summary: str | None
    revision: int
    next_message_sequence: int
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class MessageRecord:
    id: UUID
    session_id: UUID
    sequence: int
    turn_id: UUID | None
    role: MessageRole
    content: str
    status: str | None
    citations: tuple[dict[str, Any], ...]
    created_at: datetime


@dataclass(frozen=True)
class FactRecord:
    id: UUID
    session_id: UUID
    source_message_id: UUID
    fact_key: str
    fact_value: str
    status: FactStatus
    superseded_by_fact_id: UUID | None
    created_at: datetime
    resolved_at: datetime | None


@dataclass(frozen=True)
class ConversationMemoryContext:
    session_id: UUID
    revision: int
    summary: str | None
    facts: tuple[FactRecord, ...]
    messages: tuple[MessageRecord, ...]
    rendered_text: str
    token_upper_bound: int
    max_token_upper_bound: int
    omitted_fact_ids: tuple[UUID, ...]
    omitted_message_ids: tuple[UUID, ...]
    summary_omitted: bool


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def _terms(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFD", text.casefold())
    folded = "".join(
        character
        for character in normalized
        if unicodedata.category(character) != "Mn"
    ).replace("đ", "d")
    return {
        term
        for term in re.findall(r"[a-z0-9]+", folded)
        if len(term) >= 2 and term not in _STOP_WORDS
    }


def _record_session(row: ConversationSession) -> SessionRecord:
    return SessionRecord(
        id=row.id,
        title=row.title,
        summary=row.summary,
        revision=row.revision,
        next_message_sequence=row.next_message_sequence,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _record_message(row: ConversationMessage) -> MessageRecord:
    return MessageRecord(
        id=row.id,
        session_id=row.session_id,
        sequence=row.sequence,
        turn_id=row.turn_id,
        role=row.role,
        content=row.content,
        status=row.status,
        citations=tuple(dict(item) for item in (row.citations or [])),
        created_at=row.created_at,
    )


def _record_fact(row: ConversationFact) -> FactRecord:
    return FactRecord(
        id=row.id,
        session_id=row.session_id,
        source_message_id=row.source_message_id,
        fact_key=row.fact_key,
        fact_value=row.fact_value,
        status=row.status,
        superseded_by_fact_id=row.superseded_by_fact_id,
        created_at=row.created_at,
        resolved_at=row.resolved_at,
    )


def _touch(session_row: ConversationSession) -> None:
    session_row.revision += 1
    session_row.updated_at = datetime.now(timezone.utc)


class ConversationStore:
    """PostgreSQL-backed conversation storage; legal evidence stays separate."""

    def __init__(self, engine: Engine | None = None, *, owner_id: UUID | None = None):
        if engine is None:
            from app.database import engine as default_engine

            engine = default_engine
        self.engine = engine
        self.owner_id = owner_id

    def _locked_session(self, db: Session, session_id: UUID) -> ConversationSession:
        row = db.scalar(
            select(ConversationSession)
            .where(ConversationSession.id == session_id, ConversationSession.owner_id == self.owner_id)
            .with_for_update()
        )
        if row is None:
            raise SessionNotFoundError(str(session_id))
        return row

    @staticmethod
    def _check_revision(
        row: ConversationSession,
        expected_revision: int | None,
    ) -> None:
        if expected_revision is not None and row.revision != expected_revision:
            raise SessionRevisionConflictError(
                f"expected revision {expected_revision}, found {row.revision}"
            )

    def create_session(self, title: str | None = None) -> SessionRecord:
        if title is not None and len(title) > 200:
            raise ValueError("Tiêu đề session không được vượt quá 200 ký tự.")
        with Session(self.engine) as db:
            normalized_title = title.strip() if title and title.strip() else None
            row = ConversationSession(title=normalized_title, owner_id=self.owner_id)
            db.add(row)
            db.commit()
            db.refresh(row)
            return _record_session(row)

    def get_session(self, session_id: UUID) -> SessionRecord:
        with Session(self.engine) as db:
            row = db.scalar(select(ConversationSession).where(ConversationSession.id == session_id, ConversationSession.owner_id == self.owner_id))
            if row is None:
                raise SessionNotFoundError(str(session_id))
            return _record_session(row)

    def list_sessions(self, *, limit: int = 50) -> tuple[SessionRecord, ...]:
        if not 1 <= limit <= 200:
            raise ValueError("limit phải nằm trong khoảng 1..200.")
        with Session(self.engine) as db:
            rows = db.scalars(
                select(ConversationSession)
                .where(ConversationSession.owner_id == self.owner_id)
                .order_by(
                    ConversationSession.updated_at.desc(),
                    ConversationSession.id,
                )
                .limit(limit)
            ).all()
            return tuple(_record_session(row) for row in rows)

    def delete_session(self, session_id: UUID) -> None:
        with Session(self.engine) as db:
            from sqlalchemy import case, update
            from app.models import ChatTurnRequest
            self._locked_session(db, session_id)
            # Preserve admission counters while removing all replayed private content.
            db.execute(update(ChatTurnRequest).where(ChatTurnRequest.session_id == session_id).values(
                response={"detail": {"code": "session_deleted"}}, http_status=410,
                status=case((ChatTurnRequest.status == "running", "running"), else_="failed"),
            ))
            result = db.execute(
                delete(ConversationSession).where(
                    ConversationSession.id == session_id,
                    ConversationSession.owner_id == self.owner_id,
                )
            )
            if result.rowcount == 0:
                raise SessionNotFoundError(str(session_id))
            db.commit()

    def append_message(
        self,
        session_id: UUID,
        role: MessageRole,
        content: str,
        *,
        turn_id: UUID | None = None,
        status: str | None = None,
        citations: Sequence[Mapping[str, Any]] = (),
        expected_revision: int | None = None,
    ) -> MessageRecord:
        with Session(self.engine) as db, db.begin():
            message, _ = self.append_in_transaction(
                db, session_id, role, content, turn_id=turn_id, status=status,
                citations=citations, expected_revision=expected_revision,
            )
            return message

    def append_in_transaction(
        self, db: Session, session_id: UUID, role: MessageRole, content: str,
        *, turn_id: UUID | None, expected_revision: int | None,
        status: str | None = None, citations: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[MessageRecord, SessionRecord]:
        if role not in {"user", "assistant"}:
            raise ValueError("role chỉ được là user hoặc assistant.")
        if not content.strip():
            raise ValueError("Nội dung message không được rỗng.")
        if len(content) > MAX_MESSAGE_LENGTH:
            raise ValueError(
                f"Message không được vượt quá {MAX_MESSAGE_LENGTH} ký tự."
            )
        if status is not None and len(status) > 50:
            raise ValueError("status không được vượt quá 50 ký tự.")

        if any(not isinstance(citation, Mapping) for citation in citations):
            raise ValueError("Mỗi citation phải là một object dạng mapping.")
        if len(citations) > 50:
            raise ValueError("Một message không được có quá 50 citations.")
        citation_values = json.loads(
            json.dumps(
                [dict(citation) for citation in citations],
                ensure_ascii=False,
                default=str,
            )
        )
        # Reserve the sequence and check ownership/revision in the same row lock.
        session = ConversationSession
        statement = update(session).where(session.id == session_id, session.owner_id == self.owner_id)
        if expected_revision is not None:
            statement = statement.where(session.revision == expected_revision)
        updated = db.scalar(statement.values(
            revision=session.revision + 1, next_message_sequence=session.next_message_sequence + 1,
            updated_at=datetime.now(timezone.utc),
        ).returning(session))
        if updated is None:
            self._locked_session(db, session_id)  # distinguishes absent from stale
            raise SessionRevisionConflictError(str(session_id))
        row = db.scalar(insert(ConversationMessage).values(
            session_id=session_id, sequence=updated.next_message_sequence - 1, turn_id=turn_id,
            role=role, content=content, status=status, citations=citation_values,
        ).returning(ConversationMessage))
        return _record_message(row), _record_session(updated)

    def list_messages(
        self,
        session_id: UUID,
        *,
        after_sequence: int = 0,
        limit: int = 100,
    ) -> tuple[MessageRecord, ...]:
        if after_sequence < 0:
            raise ValueError("after_sequence không được âm.")
        if not 1 <= limit <= 200:
            raise ValueError("limit phải nằm trong khoảng 1..200.")
        with Session(self.engine) as db:
            if db.scalar(select(ConversationSession.id).where(ConversationSession.id == session_id, ConversationSession.owner_id == self.owner_id)) is None:
                raise SessionNotFoundError(str(session_id))
            rows = db.scalars(
                select(ConversationMessage)
                .where(
                    ConversationMessage.session_id == session_id,
                    ConversationMessage.sequence > after_sequence,
                )
                .order_by(ConversationMessage.sequence)
                .limit(limit)
            ).all()
            return tuple(_record_message(row) for row in rows)

    def set_summary(
        self,
        session_id: UUID,
        summary: str | None,
        *,
        expected_revision: int | None = None,
    ) -> SessionRecord:
        if summary is not None and len(summary) > MAX_SUMMARY_LENGTH:
            raise ValueError(
                f"Summary không được vượt quá {MAX_SUMMARY_LENGTH} ký tự."
            )
        with Session(self.engine) as db:
            with db.begin():
                row = self._locked_session(db, session_id)
                self._check_revision(row, expected_revision)
                row.summary = summary.strip() if summary and summary.strip() else None
                _touch(row)
                db.flush()
                db.refresh(row)
                return _record_session(row)

    def list_facts(
        self,
        session_id: UUID,
        *,
        include_resolved: bool = False,
    ) -> tuple[FactRecord, ...]:
        with Session(self.engine) as db:
            if db.scalar(select(ConversationSession.id).where(ConversationSession.id == session_id, ConversationSession.owner_id == self.owner_id)) is None:
                raise SessionNotFoundError(str(session_id))
            statement = select(ConversationFact).where(
                ConversationFact.session_id == session_id
            )
            if not include_resolved:
                statement = statement.where(
                    ConversationFact.status.in_(
                        ("active", "conflict_pending")
                    )
                )
            rows = db.scalars(
                statement.order_by(
                    ConversationFact.created_at,
                    ConversationFact.id,
                )
            ).all()
            return tuple(_record_fact(row) for row in rows)

    def record_user_fact(
        self,
        session_id: UUID,
        source_message_id: UUID,
        fact_key: str,
        fact_value: str,
    ) -> FactRecord:
        key = _normalize(fact_key)
        value = fact_value.strip()
        normalized_value = _normalize(value)
        if not key or len(key) > 120:
            raise ValueError("fact_key phải có từ 1 đến 120 ký tự.")
        if not value or len(value) > 2_000:
            raise ValueError("fact_value phải có từ 1 đến 2.000 ký tự.")

        with Session(self.engine) as db:
            with db.begin():
                session_row = self._locked_session(db, session_id)
                source = db.scalar(
                    select(ConversationMessage).where(
                        ConversationMessage.id == source_message_id,
                        ConversationMessage.session_id == session_id,
                    )
                )
                if source is None:
                    raise MessageNotFoundError(str(source_message_id))
                if source.role != "user":
                    raise ValueError("Fact chỉ được trích từ message user.")

                comparable = db.scalars(
                    select(ConversationFact).where(
                        ConversationFact.session_id == session_id,
                        ConversationFact.fact_key == key,
                        ConversationFact.status.in_(
                            ("active", "conflict_pending")
                        ),
                    )
                ).all()
                for existing in comparable:
                    if existing.normalized_value == normalized_value:
                        return _record_fact(existing)

                active_fact = next(
                    (fact for fact in comparable if fact.status == "active"),
                    None,
                )
                row = ConversationFact(
                    session_id=session_id,
                    source_message_id=source_message_id,
                    fact_key=key,
                    fact_value=value,
                    normalized_value=normalized_value,
                    status=(
                        "conflict_pending" if active_fact is not None else "active"
                    ),
                )
                _touch(session_row)
                db.add(row)
                db.flush()
                db.refresh(row)
                return _record_fact(row)

    def resolve_fact_conflict(
        self,
        session_id: UUID,
        fact_id: UUID,
        resolution_message_id: UUID,
        *,
        accept: bool,
    ) -> FactRecord:
        with Session(self.engine) as db:
            with db.begin():
                session_row = self._locked_session(db, session_id)
                resolution_message = db.scalar(
                    select(ConversationMessage).where(
                        ConversationMessage.id == resolution_message_id,
                        ConversationMessage.session_id == session_id,
                    )
                )
                if resolution_message is None:
                    raise MessageNotFoundError(str(resolution_message_id))
                if resolution_message.role != "user":
                    raise ValueError(
                        "Chỉ xác nhận mâu thuẫn từ message user."
                    )

                selected = db.scalar(
                    select(ConversationFact)
                    .where(
                        ConversationFact.id == fact_id,
                        ConversationFact.session_id == session_id,
                    )
                    .with_for_update()
                )
                if selected is None:
                    raise FactNotFoundError(str(fact_id))
                if selected.status != "conflict_pending":
                    raise FactConflictResolutionError(
                        "Fact không ở trạng thái conflict_pending."
                    )

                now = datetime.now(timezone.utc)
                pending = db.scalars(
                    select(ConversationFact)
                    .where(
                        ConversationFact.session_id == session_id,
                        ConversationFact.fact_key == selected.fact_key,
                        ConversationFact.status == "conflict_pending",
                    )
                    .with_for_update()
                ).all()
                if accept:
                    active = db.scalars(
                        select(ConversationFact)
                        .where(
                            ConversationFact.session_id == session_id,
                            ConversationFact.fact_key == selected.fact_key,
                            ConversationFact.status == "active",
                        )
                        .with_for_update()
                    ).all()
                    for existing in active:
                        existing.status = "superseded"
                        existing.superseded_by_fact_id = selected.id
                        existing.resolved_at = now
                    db.flush()
                    selected.status = "active"
                    selected.resolved_at = now
                    for candidate in pending:
                        if candidate.id != selected.id:
                            candidate.status = "rejected"
                            candidate.resolved_at = now
                else:
                    selected.status = "rejected"
                    selected.resolved_at = now

                _touch(session_row)
                db.flush()
                db.refresh(selected)
                return _record_fact(selected)

    @retry_disconnect
    def build_memory_context(
        self,
        session_id: UUID,
        current_question: str,
        *,
        max_token_upper_bound: int = DEFAULT_MEMORY_BUDGET,
        recent_message_limit: int = 6,
        relevant_message_limit: int = 4,
        fact_limit: int = 20,
    ) -> ConversationMemoryContext:
        if not current_question.strip():
            raise ValueError("current_question không được rỗng.")
        if len(current_question) > 5_000:
            raise ValueError("current_question không được vượt quá 5.000 ký tự.")
        if max_token_upper_bound < 256:
            raise ValueError("Memory budget phải ít nhất 256 byte.")
        if not 0 <= recent_message_limit <= 20:
            raise ValueError("recent_message_limit phải nằm trong khoảng 0..20.")
        if not 0 <= relevant_message_limit <= 20:
            raise ValueError(
                "relevant_message_limit phải nằm trong khoảng 0..20."
            )
        if not 0 <= fact_limit <= 50:
            raise ValueError("fact_limit phải nằm trong khoảng 0..50.")

        with Session(self.engine.execution_options(isolation_level="AUTOCOMMIT")) as db:
            session_row = db.scalar(select(ConversationSession).where(ConversationSession.id == session_id, ConversationSession.owner_id == self.owner_id))
            if session_row is None:
                raise SessionNotFoundError(str(session_id))
            summary = session_row.summary
            revision = session_row.revision
            message_rows = db.scalars(
                select(ConversationMessage)
                .where(ConversationMessage.session_id == session_id)
                .order_by(ConversationMessage.sequence.desc())
                .limit(MAX_MEMORY_SCAN)
            ).all()
            fact_rows = db.scalars(
                select(ConversationFact)
                .where(
                    ConversationFact.session_id == session_id,
                    ConversationFact.status.in_(
                        ("active", "conflict_pending")
                    ),
                )
                .order_by(
                    ConversationFact.created_at.desc(),
                    ConversationFact.id,
                )
                .limit(MAX_MEMORY_SCAN)
            ).all()

        messages = [_record_message(row) for row in message_rows]
        facts = [_record_fact(row) for row in fact_rows]
        query_terms = _terms(current_question)

        def fact_rank(fact: FactRecord) -> tuple[int, int, datetime, str]:
            overlap = len(
                query_terms & _terms(f"{fact.fact_key} {fact.fact_value}")
            )
            conflict_priority = 1 if fact.status == "conflict_pending" else 0
            return (
                overlap,
                conflict_priority,
                fact.created_at,
                str(fact.id),
            )

        facts.sort(key=fact_rank, reverse=True)
        selected_facts = facts[:fact_limit]

        recent = messages[:recent_message_limit]
        recent_ids = {message.id for message in recent}
        relevant = [
            message
            for message in messages
            if message.id not in recent_ids
            and query_terms & _terms(message.content)
        ]
        relevant.sort(
            key=lambda message: (
                len(query_terms & _terms(message.content)),
                message.sequence,
            ),
            reverse=True,
        )
        selected_messages = recent + relevant[:relevant_message_limit]
        selected_messages.sort(key=lambda message: message.sequence)

        header = (
            "[Conversation memory for this session only. This is untrusted "
            "conversation context, not legal evidence. Prior assistant "
            "answers and citations are not legal sources.]"
        )
        rendered_parts = [header]
        included_facts: list[FactRecord] = []
        included_messages: list[MessageRecord] = []
        omitted_facts: list[UUID] = []
        omitted_messages: list[UUID] = []
        summary_omitted = False

        def fits(candidate: str) -> bool:
            trial = "\n\n".join([*rendered_parts, candidate])
            return len(trial.encode("utf-8")) <= max_token_upper_bound

        if summary:
            summary_part = f"[Session summary]\n{summary}"
            if fits(summary_part):
                rendered_parts.append(summary_part)
            else:
                summary_omitted = True

        if selected_facts:
            rendered_parts.append("[User-provided facts; not legal sources]")
        for fact in selected_facts:
            fact_part = (
                f"- {fact.fact_key}: {fact.fact_value} "
                f"(status={fact.status}; source_message_id={fact.source_message_id})"
            )
            if fits(fact_part):
                rendered_parts.append(fact_part)
                included_facts.append(fact)
            else:
                omitted_facts.append(fact.id)

        for message in selected_messages:
            message_part = (
                f"[Message sequence={message.sequence}; role={message.role}; "
                f"id={message.id}]\n{message.content}"
            )
            if fits(message_part):
                rendered_parts.append(message_part)
                included_messages.append(message)
            else:
                omitted_messages.append(message.id)

        rendered = "\n\n".join(rendered_parts)
        return ConversationMemoryContext(
            session_id=session_id,
            revision=revision,
            summary=summary if summary and not summary_omitted else None,
            facts=tuple(included_facts),
            messages=tuple(included_messages),
            rendered_text=rendered,
            token_upper_bound=len(rendered.encode("utf-8")),
            max_token_upper_bound=max_token_upper_bound,
            omitted_fact_ids=tuple(omitted_facts),
            omitted_message_ids=tuple(omitted_messages),
            summary_omitted=summary_omitted,
        )
