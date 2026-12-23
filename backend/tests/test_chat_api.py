import json
from datetime import datetime, timezone
from types import SimpleNamespace
import unittest
from uuid import UUID, uuid4
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from app.answering import AnswerCitation, AnswerResult
from app.chat_api import classify_message_type, get_conversation_store
from app.conversation_store import (
    SessionNotFoundError,
    SessionRevisionConflictError,
)
from app.main import app
from app.auth import CurrentUser, get_current_user
from app.scenario_answering import (
    SituationAnswerResult,
    SituationIssueResult,
)


class FakeConversationStore:
    def __init__(self):
        self.sessions = {}
        self.messages = {}
        self.memory_question = None
        self.fail_memory = False

    def create_session(self, title=None):
        now = datetime.now(timezone.utc)
        row = SimpleNamespace(
            id=uuid4(),
            title=title,
            revision=0,
            next_message_sequence=1,
            created_at=now,
            updated_at=now,
        )
        self.sessions[row.id] = row
        self.messages[row.id] = []
        return row

    def list_sessions(self, *, limit=50):
        return tuple(self.sessions.values())[:limit]

    def get_session(self, session_id):
        row = self.sessions.get(session_id)
        if row is None:
            raise SessionNotFoundError(str(session_id))
        return row

    def list_messages(self, session_id, *, after_sequence=0, limit=100):
        self.get_session(session_id)
        return tuple(
            message
            for message in self.messages[session_id]
            if message.sequence > after_sequence
        )[:limit]

    def append_message(
        self,
        session_id,
        role,
        content,
        *,
        turn_id=None,
        status=None,
        citations=(),
        expected_revision=None,
    ):
        row = self.get_session(session_id)
        if expected_revision is not None and row.revision != expected_revision:
            raise SessionRevisionConflictError("stale revision")
        record = SimpleNamespace(
            id=uuid4(),
            session_id=session_id,
            sequence=row.next_message_sequence,
            turn_id=turn_id,
            role=role,
            content=content,
            status=status,
            citations=tuple(dict(citation) for citation in citations),
            created_at=datetime.now(timezone.utc),
        )
        self.messages[session_id].append(record)
        row.next_message_sequence += 1
        row.revision += 1
        row.updated_at = record.created_at
        return record

    def build_memory_context(self, session_id, current_question):
        self.get_session(session_id)
        if self.fail_memory:
            raise SQLAlchemyError("memory storage unavailable")
        self.memory_question = current_question
        return SimpleNamespace(
            rendered_text="session-only memory",
            messages=tuple(self.messages[session_id]),
        )

    def delete_session(self, session_id):
        self.get_session(session_id)
        del self.sessions[session_id]
        del self.messages[session_id]


def _citation(chunk_id=None):
    return AnswerCitation(
        chunk_id=chunk_id or uuid4(),
        document_title="Bộ luật Dân sự 2015",
        document_number="91/2015/QH13",
        article_label="Điều 20",
        child_label="Điều 20, Khoản 1",
        page_start=10,
        page_end=10,
        quote="Người thành niên là người từ đủ mười tám tuổi trở lên.",
    )


def _answer(status="answered", *, answer="Đã xác minh.", citations=None):
    return AnswerResult(
        status=status,
        answer=answer,
        citations=tuple(citations or ()),
        evidence_status="ready",
        model="test-model",
        prompt_tokens=50,
        completion_tokens=20,
        error_code=("provider_request_failed" if status == "provider_error" else None),
        error_type=("APIConnectionError" if status == "provider_error" else None),
    )


def _parse_sse(body: str):
    events = []
    for block in body.strip().split("\n\n"):
        lines = block.splitlines()
        event_name = next(
            (line.removeprefix("event:").strip() for line in lines if line.startswith("event:")),
            "message",
        )
        data_line = next(
            (line.removeprefix("data:").strip() for line in lines if line.startswith("data:")),
            None,
        )
        if data_line is not None:
            events.append((event_name, json.loads(data_line)))
    return events


class ChatApiTest(unittest.TestCase):
    def setUp(self):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(UUID("00000000-0000-4000-8000-000000000001"), "test@example.com", "user")
        self.store = FakeConversationStore()
        app.dependency_overrides[get_conversation_store] = lambda: self.store
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_openapi_documents_chat_routes_and_custom_errors(self):
        schema = app.openapi()
        self.assertEqual(schema["openapi"], "3.1.0")
        message_type_schema = schema["components"]["schemas"]["ChatMessageRequest"]["properties"]["message_type"]
        self.assertIn("auto", message_type_schema["enum"])
        self.assertEqual(message_type_schema["default"], "auto")
        self.assertIn("/sessions/{session_id}/messages", schema["paths"])
        responses = schema["paths"]["/sessions/{session_id}/messages"]["post"][
            "responses"
        ]
        self.assertTrue({"200", "404", "409", "422", "502", "503"}.issubset(responses))
        provider_schema = responses["502"]["content"]["application/json"]["schema"]
        self.assertEqual(
            provider_schema["oneOf"][0]["$ref"],
            "#/components/schemas/ChatTurnOut",
        )
        self.assertIn("/sessions/{session_id}/messages/stream", schema["paths"])
        issue_fields = schema["components"]["schemas"]["IssueOut"]["properties"]
        self.assertNotIn("question", issue_fields)
        self.assertNotIn("search_query", issue_fields)
        stream_response = schema["paths"][
            "/sessions/{session_id}/messages/stream"
        ]["post"]["responses"]["200"]
        self.assertIn("text/event-stream", stream_response["content"])
        self.assertIn("/documents", schema["paths"])
        upload_request = schema["paths"]["/documents"]["post"]["requestBody"]
        self.assertIn("multipart/form-data", upload_request["content"])
        self.assertIn("/ingestion-jobs/{job_id}", schema["paths"])

    def test_auto_intent_classification_distinguishes_questions_and_facts(self):
        self.assertEqual(
            classify_message_type("Điều 20 Bộ luật Dân sự quy định gì về người thành niên?"),
            "question",
        )
        self.assertEqual(
            classify_message_type("Tôi muốn biết quy định về người thành niên."),
            "question",
        )
        self.assertEqual(
            classify_message_type("Tôi muốn hỏi thủ tục ly hôn và cần giấy tờ gì?"),
            "question",
        )
        self.assertEqual(
            classify_message_type(
                "Tôi bị công ty chấm dứt hợp đồng sau khi nghỉ thai sản, tôi có thể làm gì?"
            ),
            "situation",
        )
        self.assertEqual(
            classify_message_type("Tôi có một tình huống cần phân tích theo tài liệu."),
            "situation",
        )

    def test_auto_message_routes_factual_description_to_situation_answerer(self):
        session_id = self.client.post("/sessions", json={}).json()["id"]
        situation = SituationAnswerResult(
            status="answered",
            answer="Có căn cứ để xem xét.",
            issues=(),
            model="test-model",
            prompt_tokens=40,
            completion_tokens=15,
        )
        with (
            patch("app.chat_api.answer_situation", return_value=situation) as answer_situation,
            patch("app.chat_api.answer_question") as answer_question,
        ):
            response = self.client.post(
                f"/sessions/{session_id}/messages",
                json={
                    "content": "Tôi bị công ty chấm dứt hợp đồng sau khi nghỉ thai sản, tôi có thể làm gì?",
                    "expected_revision": 0,
                },
            )

        self.assertEqual(response.status_code, 200)
        answer_situation.assert_called_once()
        answer_question.assert_not_called()
        self.assertEqual(response.json()["answer"], "Có căn cứ để xem xét.")

    def test_streaming_route_sends_progress_then_persisted_verified_turn(self):
        session_id = self.client.post("/sessions", json={}).json()["id"]
        citation = _citation()

        def streamed_answer(_question, *, on_progress=None, **_kwargs):
            on_progress("retrieving")
            on_progress("validating")
            return _answer(citations=[citation])

        with patch(
            "app.chat_api.answer_question",
            side_effect=streamed_answer,
        ):
            response = self.client.post(
                f"/sessions/{session_id}/messages/stream",
                json={"content": "Người thành niên từ bao nhiêu tuổi?", "expected_revision": 0},
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        events = _parse_sse(response.text)
        progress = [payload["stage"] for name, payload in events if name == "progress"]
        self.assertEqual(
            progress,
            ["accepted", "received", "classifying", "retrieving", "validating", "saving"],
        )
        completed = [payload for name, payload in events if name == "complete"]
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["status"], "answered")
        self.assertEqual(completed[0]["assistant_message"]["content"], "Đã xác minh.")
        self.assertEqual(
            completed[0]["assistant_message"]["citations"][0]["chunk_id"],
            str(citation.chunk_id),
        )

    def test_streaming_route_preserves_revision_conflict_as_error_event(self):
        session_id = UUID(self.client.post("/sessions", json={}).json()["id"])
        self.store.append_message(session_id, "user", "Lượt trước")

        response = self.client.post(
            f"/sessions/{session_id}/messages/stream",
            json={"content": "Câu hỏi mới", "expected_revision": 0},
        )

        events = _parse_sse(response.text)
        errors = [payload for name, payload in events if name == "error"]
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["status_code"], 409)
        self.assertEqual(errors[0]["detail"]["code"], "session_revision_conflict")

    def test_session_lifecycle_and_grounded_question_round_trip(self):
        create = self.client.post("/sessions", json={"title": "Hợp đồng"})
        self.assertEqual(create.status_code, 201)
        session = create.json()
        session_id = UUID(session["id"])

        citation = _citation()
        with patch(
            "app.chat_api.answer_question",
            return_value=_answer(citations=[citation]),
        ) as answer_question:
            response = self.client.post(
                f"/sessions/{session_id}/messages",
                json={
                    "content": "Người thành niên từ bao nhiêu tuổi?",
                    "expected_revision": 0,
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "answered")
        self.assertEqual(body["session"]["revision"], 2)
        self.assertEqual(body["user_message"]["sequence"], 1)
        self.assertEqual(body["assistant_message"]["sequence"], 2)
        self.assertEqual(
            body["assistant_message"]["citations"][0]["chunk_id"],
            str(citation.chunk_id),
        )
        self.assertNotIn("quote", body["assistant_message"]["citations"][0])
        self.assertEqual(self.store.memory_question, "Người thành niên từ bao nhiêu tuổi?")
        self.assertEqual(
            answer_question.call_args.kwargs["conversation_context"],
            "session-only memory",
        )

        history = self.client.get(f"/sessions/{session_id}/messages")
        self.assertEqual(history.status_code, 200)
        self.assertEqual([message["role"] for message in history.json()["messages"]], ["user", "assistant"])
        history_citation = history.json()["messages"][1]["citations"][0]
        self.assertNotIn("quote", history_citation)

        listed = self.client.get("/sessions")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()[0]["id"], str(session_id))

        deleted = self.client.delete(f"/sessions/{session_id}")
        self.assertEqual(deleted.status_code, 204)
        self.assertEqual(
            self.client.get(f"/sessions/{session_id}/messages").status_code,
            404,
        )

    def test_situation_round_trip_keeps_issue_citations_separate(self):
        session_id = self.client.post("/sessions", json={}).json()["id"]
        citation = _citation()
        issue_answer = _answer(citations=[citation])
        issue = SituationIssueResult(
            index=1,
            question="Có cần xin phép?",
            search_query="dùng ảnh khách hàng quảng cáo",
            result=issue_answer,
        )
        situation = SituationAnswerResult(
            status="answered",
            answer="Vấn đề 1: Có căn cứ.",
            issues=(issue,),
            model="test-model",
            prompt_tokens=75,
            completion_tokens=25,
        )

        with patch(
            "app.chat_api.answer_situation",
            return_value=situation,
        ) as answer_situation:
            response = self.client.post(
                f"/sessions/{session_id}/messages",
                json={
                    "content": "Doanh nghiệp dùng ảnh khách hàng.",
                    "message_type": "situation",
                    "expected_revision": 0,
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertNotIn("question", body["issues"][0])
        self.assertNotIn("search_query", body["issues"][0])
        self.assertEqual(body["issues"][0]["citations"][0]["chunk_id"], str(citation.chunk_id))
        self.assertNotIn("quote", body["issues"][0]["citations"][0])
        stored_citation = body["assistant_message"]["citations"][0]
        self.assertEqual(stored_citation["issue_index"], 1)
        self.assertEqual(stored_citation["issue_status"], "answered")
        self.assertNotIn("quote", stored_citation)
        self.assertNotIn("issue_question", stored_citation)
        self.assertEqual(
            answer_situation.call_args.kwargs["conversation_context"],
            "session-only memory",
        )

    def test_follow_up_passes_only_prior_user_questions_for_legal_scope(self):
        session_id = UUID(self.client.post("/sessions", json={}).json()["id"])
        previous_question = "Điều 1 của luật dân sự là gì?"
        self.store.append_message(session_id, "user", previous_question)
        self.store.append_message(session_id, "assistant", "Câu trả lời trước.")

        with patch(
            "app.chat_api.answer_question",
            return_value=_answer(),
        ) as answer_question:
            response = self.client.post(
                f"/sessions/{session_id}/messages",
                json={
                    "content": "Điều 5 là gì?",
                    "expected_revision": 2,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            answer_question.call_args.kwargs["prior_user_questions"],
            (previous_question,),
        )

    def test_stale_revision_is_conflict_and_does_not_call_answerer(self):
        session_id = self.client.post("/sessions", json={}).json()["id"]
        self.store.append_message(UUID(session_id), "user", "Lượt trước")

        with patch("app.chat_api.answer_question") as answer_question:
            response = self.client.post(
                f"/sessions/{session_id}/messages",
                json={"content": "Câu hỏi mới", "expected_revision": 0},
            )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"]["code"], "session_revision_conflict")
        answer_question.assert_not_called()

    def test_provider_error_is_persisted_and_returned_as_gateway_error(self):
        session_id = self.client.post("/sessions", json={}).json()["id"]
        with patch(
            "app.chat_api.answer_question",
            return_value=_answer("provider_error", answer=None),
        ):
            response = self.client.post(
                f"/sessions/{session_id}/messages",
                json={"content": "Câu hỏi", "expected_revision": 0},
            )

        self.assertEqual(response.status_code, 502)
        body = response.json()
        self.assertEqual(body["status"], "provider_error")
        self.assertEqual(body["assistant_message"]["status"], "provider_error")
        self.assertEqual(len(self.store.messages[UUID(session_id)]), 2)

    def test_memory_storage_error_fails_closed_before_answer_generation(self):
        session_id = self.client.post("/sessions", json={}).json()["id"]
        self.store.fail_memory = True

        with patch("app.chat_api.answer_question") as answer_question:
            response = self.client.post(
                f"/sessions/{session_id}/messages",
                json={"content": "Câu hỏi", "expected_revision": 0},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["code"], "storage_unavailable")
        answer_question.assert_not_called()
        messages = self.store.messages[UUID(session_id)]
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].role, "user")

    def test_invalid_input_and_missing_session_have_distinct_errors(self):
        session_id = str(uuid4())
        invalid = self.client.post(
            f"/sessions/{session_id}/messages",
            json={"content": "  ", "expected_revision": 0},
        )
        self.assertEqual(invalid.status_code, 422)

        missing = self.client.get(f"/sessions/{session_id}/messages")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["detail"]["code"], "session_not_found")


if __name__ == "__main__":
    unittest.main()
