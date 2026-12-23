"""HTTP API for durable, evidence-grounded multi-turn chat."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse
from openai import OpenAIError
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models import ChatTurnRequest

from app.answering import answer_question, invalid_output_message
from app.conversation_store import (
    ConversationStore,
    SessionNotFoundError,
    SessionRevisionConflictError,
)
from app.scenario_answering import answer_situation
from app.auth import CurrentUser, get_current_user
from app.observability import record_usage
from app.config import get_settings
from app.observability import bind_context, deadline, event, operation, remaining_timeout
from app import turns
from app.database import retry_disconnect
from app.validity import turn_filters


logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"], dependencies=[Depends(get_current_user)])


class CreateSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class SessionOut(BaseModel):
    id: UUID
    title: str | None
    revision: int
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    id: UUID
    session_id: UUID
    sequence: int
    turn_id: UUID | None
    role: Literal["user", "assistant"]
    content: str
    status: str | None
    citations: list[dict[str, Any]]
    created_at: datetime


class HistoryOut(BaseModel):
    session: SessionOut
    messages: list[MessageOut]
    next_after_sequence: int | None


class ChatMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=5_000)
    message_type: Literal["auto", "question", "situation"] = "auto"
    expected_revision: int = Field(ge=0)
    client_request_id: UUID | None = None

    @field_validator("content")
    @classmethod
    def strip_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("content không được để trống.")
        return value


_SITUATION_CUES = (
    "tinh huong",
    "su viec",
    "dien bien",
    "chuyen xay ra",
    "tranh chap",
    "phan tich tinh huong",
)
_FIRST_PERSON_CUES = (
    "toi",
    "chung toi",
    "gia dinh toi",
    "cong ty toi",
    "vo toi",
    "chong toi",
)
_FACT_ACTION_CUES = (
    "ky hop dong",
    "ky ket",
    "mua",
    "ban",
    "chuyen nhuong",
    "cho thue",
    "khong tra",
    "sa thai",
    "cham dut",
    "tu choi",
    "phat hien",
    "xay ra",
    "gay thiet hai",
    "nhan duoc",
    "lap bien ban",
    "xu phat",
    "khong thanh toan",
    "khong dong",
    "thu hoi",
    "danh dap",
    "nghi thai san",
    "ly hon",
    "tai nan",
)
_CLEAR_EVENT_CUES = (
    "cham dut",
    "sa thai",
    "khong tra",
    "tu choi",
    "phat hien",
    "xay ra",
    "gay thiet hai",
    "nhan duoc",
    "lap bien ban",
    "xu phat",
    "khong thanh toan",
    "thu hoi",
    "danh dap",
    "tai nan",
)
_LEGAL_INFORMATION_CUES = (
    "quy dinh",
    "thu tuc",
    "dieu kien",
    "khai niem",
    "la gi",
    "bao nhieu",
    "khi nao",
    "the nao",
    "can giay to gi",
    "quyen loi",
    "nghia vu",
)
_FACT_SEQUENCE_CUES = ("sau do", "sau khi", "truoc do", "nhung", "trong khi", "den khi")


def _normalize_intent_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
    without_marks = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return re.sub(r"\s+", " ", without_marks).strip()


def _has_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def classify_message_type(content: str) -> Literal["question", "situation"]:
    """Choose the situation pipeline only when the message contains factual cues.

    Ambiguous messages default to the direct-question pipeline, which can still
    retrieve and answer questions that include a short factual description.
    """
    text = _normalize_intent_text(content)
    if any(_has_phrase(text, cue) for cue in _SITUATION_CUES):
        return "situation"

    has_first_person = any(_has_phrase(text, cue) for cue in _FIRST_PERSON_CUES)
    has_fact_action = any(_has_phrase(text, cue) for cue in _FACT_ACTION_CUES)
    has_clear_event = any(_has_phrase(text, cue) for cue in _CLEAR_EVENT_CUES)
    if has_first_person and has_clear_event:
        return "situation"
    if any(_has_phrase(text, cue) for cue in _LEGAL_INFORMATION_CUES):
        return "question"
    if has_first_person and has_fact_action:
        return "situation"

    action_count = sum(_has_phrase(text, cue) for cue in _FACT_ACTION_CUES)
    has_sequence = any(_has_phrase(text, cue) for cue in _FACT_SEQUENCE_CUES)
    if len(text) >= 70 and action_count >= 2 and has_sequence:
        return "situation"
    return "question"


class IssueOut(BaseModel):
    index: int
    status: str
    answer: str | None
    evidence_status: str
    citations: list[dict[str, Any]]


class ChatTurnOut(BaseModel):
    session: SessionOut
    user_message: MessageOut
    assistant_message: MessageOut
    status: str
    answer: str
    issues: list[IssueOut] = Field(default_factory=list)
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: dict[str, str | None] | None = None


class APIErrorDetail(BaseModel):
    code: str
    message: str | None = None
    user_message: MessageOut | None = None
    assistant_message: MessageOut | None = None


class APIErrorOut(BaseModel):
    detail: APIErrorDetail


def get_conversation_store(user: CurrentUser = Depends(get_current_user)) -> ConversationStore:
    return ConversationStore(owner_id=user.id)


def _session_out(record) -> SessionOut:
    return SessionOut(
        id=record.id,
        title=record.title,
        revision=record.revision,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _message_out(record) -> MessageOut:
    return MessageOut(
        id=record.id,
        session_id=record.session_id,
        sequence=record.sequence,
        turn_id=record.turn_id,
        role=record.role,
        content=record.content,
        status=record.status,
        citations=[_public_citation_payload(citation) for citation in record.citations],
        created_at=record.created_at,
    )


def _citation_dict(citation) -> dict[str, Any]:
    return _public_citation_payload(asdict(citation))


def _public_citation_payload(citation: dict[str, Any]) -> dict[str, Any]:
    value = dict(citation)
    value.pop("quote", None)
    if value.get("chunk_id") is not None:
        value["chunk_id"] = str(value["chunk_id"])
    return value


def _storage_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={"code": "storage_unavailable"},
    )


def _handle_store_exception(exc: Exception) -> None:
    if isinstance(exc, SessionNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "session_not_found"},
        ) from exc
    if isinstance(exc, SessionRevisionConflictError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "session_revision_conflict"},
        ) from exc
    if isinstance(exc, SQLAlchemyError):
        raise _storage_unavailable() from exc
    if isinstance(exc, ValueError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "invalid_request", "message": str(exc)},
        ) from exc
    raise exc


def _assistant_failure_text(status_value: str, error_code: str | None = None) -> str:
    if status_value == "provider_error":
        return (
            "Mình chưa thể xử lý câu hỏi vì dịch vụ trả lời đang gặp lỗi. "
            "Bạn thử lại sau nhé."
        )
    if status_value == "invalid_model_output":
        return invalid_output_message(error_code)
    return "Mình đang gặp lỗi khi tra cứu tài liệu. Bạn thử lại sau nhé."


def _notify_progress(callback: Callable[[str], None] | None, stage: str) -> None:
    if callback is None:
        return
    try:
        callback(stage)
    except Exception:
        logger.debug("Chat progress listener is no longer available", exc_info=True)


def _failure_payload(
    *,
    code: str,
    user_message,
    assistant_message=None,
) -> dict[str, Any]:
    return {
        "code": code,
        "user_message": (
            _message_out(user_message).model_dump(mode="json")
            if user_message is not None
            else None
        ),
        "assistant_message": (
            _message_out(assistant_message).model_dump(mode="json")
            if assistant_message is not None
            else None
        ),
    }


def _persist_failure_message(
    store: ConversationStore,
    *,
    session_id: UUID,
    turn_id: UUID,
    expected_revision: int,
    status_value: str,
    content: str,
):
    return store.append_message(
        session_id,
        "assistant",
        content,
        turn_id=turn_id,
        status=status_value,
        expected_revision=expected_revision,
    )


@router.post(
    "/sessions",
    response_model=SessionOut,
    status_code=status.HTTP_201_CREATED,
    responses={
        503: {
            "model": APIErrorOut,
            "description": "PostgreSQL không sẵn sàng.",
        }
    },
)
def create_session(
    payload: CreateSessionRequest,
    store: ConversationStore = Depends(get_conversation_store),
) -> SessionOut:
    try:
        return _session_out(store.create_session(payload.title))
    except (SQLAlchemyError, ValueError) as exc:
        _handle_store_exception(exc)


@router.get(
    "/sessions",
    response_model=list[SessionOut],
    responses={
        503: {
            "model": APIErrorOut,
            "description": "PostgreSQL không sẵn sàng.",
        }
    },
)
def list_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    store: ConversationStore = Depends(get_conversation_store),
) -> list[SessionOut]:
    try:
        return [_session_out(row) for row in store.list_sessions(limit=limit)]
    except SQLAlchemyError as exc:
        _handle_store_exception(exc)


@router.get(
    "/sessions/{session_id}/messages",
    response_model=HistoryOut,
    responses={
        404: {
            "model": APIErrorOut,
            "description": "Session không tồn tại.",
        },
        503: {
            "model": APIErrorOut,
            "description": "Không đọc được lịch sử từ PostgreSQL.",
        },
    },
)
def get_session_messages(
    session_id: UUID,
    after_sequence: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=200),
    store: ConversationStore = Depends(get_conversation_store),
) -> HistoryOut:
    try:
        messages = store.list_messages(
            session_id,
            after_sequence=after_sequence,
            limit=limit,
        )
        session_record = store.get_session(session_id)
    except (SessionNotFoundError, SQLAlchemyError, ValueError) as exc:
        _handle_store_exception(exc)

    return HistoryOut(
        session=_session_out(session_record),
        messages=[_message_out(row) for row in messages],
        next_after_sequence=(
            messages[-1].sequence if len(messages) == limit and messages else None
        ),
    )


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        404: {
            "model": APIErrorOut,
            "description": "Session không tồn tại.",
        },
        503: {
            "model": APIErrorOut,
            "description": "Không xóa được session trong PostgreSQL.",
        },
    },
)
def delete_session(
    session_id: UUID,
    store: ConversationStore = Depends(get_conversation_store),
) -> Response:
    try:
        store.delete_session(session_id)
    except (SessionNotFoundError, SQLAlchemyError) as exc:
        _handle_store_exception(exc)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/sessions/{session_id}/messages",
    response_model=ChatTurnOut,
    responses={
        404: {
            "model": APIErrorOut,
            "description": "Session không tồn tại.",
        },
        409: {
            "model": APIErrorOut,
            "description": "Revision đã cũ hoặc session đổi trong lúc xử lý.",
        },
        502: {
            "description": "Provider lỗi hoặc model trả output không xác minh được.",
            "content": {
                "application/json": {
                    "schema": {
                        "oneOf": [
                            {"$ref": "#/components/schemas/ChatTurnOut"},
                            {"$ref": "#/components/schemas/APIErrorOut"},
                        ]
                    }
                }
            },
        },
        503: {
            "model": APIErrorOut,
            "description": "Storage hoặc retrieval không sẵn sàng.",
        },
    },
)
def send_message(
    session_id: UUID,
    payload: ChatMessageRequest,
    store: ConversationStore = Depends(get_conversation_store),
):
    return _process_message(session_id, payload, store)


def _process_message(
    session_id: UUID,
    payload: ChatMessageRequest,
    store: ConversationStore,
    *,
    on_progress: Callable[[str], None] | None = None,
):
    admission = None
    if getattr(store, "owner_id", None) is not None:
        admission = turns.admit(store.engine, store.owner_id, session_id, payload)
        if admission.response is not None:
            return Response(content=json.dumps(admission.response, ensure_ascii=False),
                            status_code=admission.http_status, media_type="application/json")
    turn_id = admission.turn_id if admission else uuid4()
    with bind_context(turn_id=str(turn_id)), turn_filters():
        with deadline(get_settings().turn_timeout), operation("chat.turn") as span:
            try:
                result = _execute_message(session_id, payload, store, turn_id=turn_id, admission=admission, on_progress=on_progress)
            except TimeoutError as exc:
                event("chat.completed", level=logging.ERROR, outcome="operational_error", error_code="turn_deadline_exceeded")
                if admission:
                    turns.finish(store.engine, turn_id, {"detail": {"code": "turn_deadline_exceeded"}}, 504)
                raise HTTPException(504, detail={"code": "turn_deadline_exceeded"}) from exc
            except HTTPException as exc:
                event("chat.completed", outcome="operational_error", error_code=exc.detail.get("code") if isinstance(exc.detail, dict) else "chat_failed")
                from opentelemetry.trace import Status, StatusCode
                span.set_status(Status(StatusCode.ERROR))
                if admission:
                    turns.finish(store.engine, turn_id, {"detail": exc.detail}, exc.status_code)
                raise
            except Exception:
                if admission:
                    turns.finish(store.engine, turn_id, {"detail": {"code": "chat_failed"}}, 503)
                event("chat.completed", level=logging.ERROR, outcome="operational_error", error_code="chat_failed")
                raise
            body = json.loads(result.body) if isinstance(result, Response) else result.model_dump(mode="json")
            http_status = result.status_code if isinstance(result, Response) else 200
            outcome = body.get("status", "unknown")
            span.set_attribute("chat.outcome", outcome)
            record_usage(body.get("model"), body.get("prompt_tokens"), body.get("completion_tokens"), span=span)
            if http_status >= 400:
                from opentelemetry.trace import Status, StatusCode
                span.set_status(Status(StatusCode.ERROR))
            event("chat.completed", outcome=outcome, model=body.get("model"),
                  prompt_tokens=body.get("prompt_tokens"), completion_tokens=body.get("completion_tokens"),
                  citation_count=len(body.get("assistant_message", {}).get("citations", [])))
            return result


def _execute_message(
    session_id: UUID, payload: ChatMessageRequest, store: ConversationStore,
    *, turn_id: UUID, admission=None, on_progress: Callable[[str], None] | None = None,
):
    try:
        user_message = admission.user_message if admission else store.append_message(
            session_id,
            "user",
            payload.content,
            turn_id=turn_id,
            expected_revision=payload.expected_revision,
        )
        with operation("conversation.memory"):
            memory = store.build_memory_context(session_id, payload.content)
        prior_user_questions = tuple(
            message.content
            for message in getattr(memory, "messages", ())
            if message.role == "user" and message.id != user_message.id
        )
    except (
        SessionNotFoundError,
        SessionRevisionConflictError,
        SQLAlchemyError,
        ValueError,
    ) as exc:
        _handle_store_exception(exc)
    _notify_progress(on_progress, "received")

    _notify_progress(on_progress, "classifying")
    with operation("chat.classify"):
        message_type = (
            classify_message_type(payload.content)
            if payload.message_type == "auto"
            else payload.message_type
        )

    expected_assistant_revision = payload.expected_revision + 1
    try:
        if message_type == "situation":
            result = answer_situation(
                payload.content,
                conversation_context=memory.rendered_text,
                prior_user_questions=prior_user_questions,
                on_progress=on_progress,
            )
            issues = [
                IssueOut(
                    index=issue.index,
                    status=issue.result.status,
                    answer=issue.result.answer,
                    evidence_status=issue.result.evidence_status,
                    citations=[
                        _citation_dict(citation)
                        for citation in issue.result.citations
                    ],
                )
                for issue in result.issues
            ]
            citations = [
                {
                    **_citation_dict(citation),
                    "issue_index": issue.index,
                    "issue_status": issue.result.status,
                }
                for issue in result.issues
                for citation in issue.result.citations
            ]
            answer = result.answer or _assistant_failure_text(result.status, result.error_code)
            answer_status = result.status
            model = result.model
            prompt_tokens = result.prompt_tokens
            completion_tokens = result.completion_tokens
            error_code = result.error_code
            error_type = result.error_type
        else:
            result = answer_question(
                payload.content,
                conversation_context=memory.rendered_text,
                prior_user_questions=prior_user_questions,
                on_progress=on_progress,
            )
            issues = []
            citations = [
                _citation_dict(citation) for citation in result.citations
            ]
            answer = result.answer or _assistant_failure_text(result.status, result.error_code)
            answer_status = result.status
            model = result.model
            prompt_tokens = result.prompt_tokens
            completion_tokens = result.completion_tokens
            error_code = result.error_code
            error_type = result.error_type
    except TimeoutError:
        raise
    except OpenAIError as exc:
        logger.exception("Chat retrieval provider failed")
        try:
            assistant_message = _persist_failure_message(
                store,
                session_id=session_id,
                turn_id=turn_id,
                expected_revision=expected_assistant_revision,
                status_value="provider_error",
                content=_assistant_failure_text("provider_error"),
            )
        except (SQLAlchemyError, SessionRevisionConflictError):
            assistant_message = None
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=_failure_payload(
                code="retrieval_provider_error",
                user_message=user_message,
                assistant_message=assistant_message,
            ),
        ) from exc
    except SQLAlchemyError as exc:
        logger.exception("Chat evidence storage failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_failure_payload(
                code="storage_unavailable",
                user_message=user_message,
            ),
        ) from exc
    except Exception as exc:
        logger.exception("Chat retrieval failed")
        try:
            assistant_message = _persist_failure_message(
                store,
                session_id=session_id,
                turn_id=turn_id,
                expected_revision=expected_assistant_revision,
                status_value="retrieval_error",
                content=_assistant_failure_text("retrieval_error"),
            )
        except (SQLAlchemyError, SessionRevisionConflictError):
            assistant_message = None
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_failure_payload(
                code="retrieval_unavailable",
                user_message=user_message,
                assistant_message=assistant_message,
            ),
        ) from exc

    _notify_progress(on_progress, "saving")
    remaining_timeout(1)

    def build_response(assistant_message, session_record):
        response_payload = ChatTurnOut(
            session=_session_out(session_record),
            user_message=_message_out(user_message),
            assistant_message=_message_out(assistant_message),
            status=answer_status,
            answer=answer,
            issues=issues,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            error=(
                {"code": error_code, "type": error_type}
                if error_code or error_type
                else None
            ),
        )

        if answer_status in {"provider_error", "invalid_model_output"}:
            return Response(
                content=response_payload.model_dump_json(),
                status_code=status.HTTP_502_BAD_GATEWAY,
                media_type="application/json",
            )
        return response_payload

    @retry_disconnect
    def save_answer():
        with Session(store.engine) as db, db.begin():
            try:
                message, session = store.append_in_transaction(
                    db, session_id, "assistant", answer, turn_id=turn_id,
                    status=answer_status, citations=citations,
                    expected_revision=expected_assistant_revision,
                )
            except SessionRevisionConflictError:
                # A disconnect during COMMIT may have lost only the acknowledgement.
                saved = db.get(ChatTurnRequest, turn_id)
                if saved and saved.session_id == session_id and saved.response is not None:
                    return Response(content=json.dumps(saved.response, ensure_ascii=False),
                                    status_code=saved.http_status, media_type="application/json")
                raise
            result = build_response(message, session)
            if isinstance(result, Response):
                body, code = json.loads(result.body), result.status_code
            else:
                body, code = result.model_dump(mode="json"), 200
            if not turns.finish_in_transaction(db, turn_id, body, code):
                raise HTTPException(503, detail={"code": "turn_interrupted"})
            return result

    try:
        if admission:
            return save_answer()
        assistant_message = store.append_message(
            session_id,
            "assistant",
            answer,
            turn_id=turn_id,
            status=answer_status,
            citations=citations,
            expected_revision=expected_assistant_revision,
        )
        session_record = store.get_session(session_id)
        return build_response(assistant_message, session_record)
    except (
        SessionNotFoundError,
        SessionRevisionConflictError,
        SQLAlchemyError,
        ValueError,
    ) as exc:
        if isinstance(exc, SessionRevisionConflictError):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=_failure_payload(
                    code="session_changed_during_turn",
                    user_message=user_message,
                ),
            ) from exc
        if isinstance(exc, SessionNotFoundError):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "session_not_found"},
            ) from exc
        if isinstance(exc, SQLAlchemyError):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_failure_payload(
                    code="storage_write_failed",
                    user_message=user_message,
                ),
            ) from exc
        _handle_store_exception(exc)


_PROGRESS_STAGES = frozenset({
    "received", "classifying", "planning", "retrieving", "building_evidence",
    "checking_evidence", "generating", "validating", "repairing_citations",
    "verifying_claim_support", "repairing_unsupported_answer",
    "verifying_repaired_claim_support", "saving",
    "retrieving_issue_1", "retrieving_issue_2", "retrieving_issue_3",
})


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


@router.get("/sessions/{session_id}/requests/{client_request_id}")
def request_status(session_id: UUID, client_request_id: UUID,
                   store: ConversationStore = Depends(get_conversation_store)):
    with Session(store.engine) as db:
        row = db.scalar(select(ChatTurnRequest).where(
            ChatTurnRequest.session_id == session_id, ChatTurnRequest.owner_id == store.owner_id,
            ChatTurnRequest.client_request_id == client_request_id,
        ))
        if row is None:
            raise HTTPException(404, detail={"code": "turn_not_found"})
        return {"turn_id": row.id, "status": row.status, "http_status": row.http_status, "response": row.response}


@router.post(
    "/sessions/{session_id}/messages/stream",
    responses={
        200: {
            "description": "Progress/complete SSE; lỗi phát qua event:error sau khi stream bắt đầu.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
    },
)
async def stream_message(
    session_id: UUID,
    payload: ChatMessageRequest,
    store: ConversationStore = Depends(get_conversation_store),
) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    progress_queue: asyncio.Queue[str | None] = asyncio.Queue()

    def report_progress(stage: str | None) -> None:
        try:
            loop.call_soon_threadsafe(progress_queue.put_nowait, stage)
        except RuntimeError:
            # The HTTP client's loop may have closed while the bounded turn finishes.
            pass

    def process_turn():
        try:
            return _process_message(
                session_id,
                payload,
                store,
                on_progress=report_progress,
            )
        finally:
            report_progress(None)

    async def event_stream():
        yield _sse_event("progress", {"stage": "accepted"})
        task = asyncio.create_task(asyncio.to_thread(process_turn))

        while True:
            try:
                stage = await asyncio.wait_for(progress_queue.get(), timeout=15)
            except TimeoutError:
                if task.done():
                    continue
                yield ": keep-alive\n\n"
                continue
            if stage is None:
                break
            if stage in _PROGRESS_STAGES:
                yield _sse_event("progress", {"stage": stage})

        try:
            result = await task
        except HTTPException as exc:
            yield _sse_event(
                "error",
                {"status_code": exc.status_code, "detail": exc.detail},
            )
            return
        except Exception:
            logger.exception("Chat streaming request failed")
            yield _sse_event(
                "error",
                {
                    "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "detail": {"code": "chat_stream_failed"},
                },
            )
            return

        if isinstance(result, Response):
            try:
                turn_payload = json.loads(result.body)
            except (TypeError, json.JSONDecodeError):
                yield _sse_event(
                    "error",
                    {
                        "status_code": result.status_code,
                        "detail": {"code": "invalid_stream_response"},
                    },
                )
                return
            if "detail" in turn_payload and "assistant_message" not in turn_payload:
                yield _sse_event("error", {"status_code": result.status_code, "detail": turn_payload["detail"]})
                return
        else:
            turn_payload = result.model_dump(mode="json")

        yield _sse_event("complete", turn_payload)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
