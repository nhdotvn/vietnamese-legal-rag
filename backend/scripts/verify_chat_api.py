"""Exercise the chat HTTP routes against PostgreSQL without calling an LLM."""

from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.answering import AnswerCitation, AnswerResult
from app.chat_api import get_conversation_store
from app.conversation_store import ConversationStore, SessionNotFoundError
from app.main import app
from app.auth import CurrentUser, get_current_user


def main() -> None:
    store = ConversationStore()
    app.dependency_overrides[get_conversation_store] = lambda: store
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(uuid4(), "integration@example.test", "user")
    session_id = None

    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200, health.text

            created = client.post(
                "/sessions",
                json={"title": "Chat API integration check"},
            )
            assert created.status_code == 201, created.text
            session = created.json()
            session_id = session["id"]

            citation = AnswerCitation(
                chunk_id=uuid4(),
                document_title="Bộ luật Dân sự 2015",
                document_number="91/2015/QH13",
                article_label="Điều 20",
                child_label="Điều 20, Khoản 1",
                page_start=10,
                page_end=10,
                quote="Người thành niên là người từ đủ mười tám tuổi trở lên.",
            )
            answer = AnswerResult(
                status="answered",
                answer="Người thành niên là người từ đủ mười tám tuổi trở lên.",
                citations=(citation,),
                evidence_status="ready",
                model="integration-test-model",
                prompt_tokens=40,
                completion_tokens=18,
            )
            with patch(
                "app.chat_api.answer_question",
                return_value=answer,
            ) as answer_question:
                posted = client.post(
                    f"/sessions/{session_id}/messages",
                    json={
                        "content": "Người thành niên từ bao nhiêu tuổi?",
                        "expected_revision": 0,
                    },
                )
            assert posted.status_code == 200, posted.text
            turn = posted.json()
            assert turn["status"] == "answered"
            assert turn["session"]["revision"] == 2
            assert [
                turn["user_message"]["role"],
                turn["assistant_message"]["role"],
            ] == ["user", "assistant"]
            assert turn["assistant_message"]["citations"][0]["chunk_id"] == str(
                citation.chunk_id
            )
            sent_memory = answer_question.call_args.kwargs["conversation_context"]
            assert "not legal evidence" in sent_memory
            assert "Người thành niên từ bao nhiêu tuổi?" in sent_memory

            history = client.get(f"/sessions/{session_id}/messages")
            assert history.status_code == 200, history.text
            assert [message["sequence"] for message in history.json()["messages"]] == [
                1,
                2,
            ]
            assert (
                history.json()["messages"][1]["citations"][0]["quote"]
                == citation.quote
            )

            stale = client.post(
                f"/sessions/{session_id}/messages",
                json={"content": "Lượt cũ", "expected_revision": 0},
            )
            assert stale.status_code == 409, stale.text
            assert stale.json()["detail"]["code"] == "session_revision_conflict"

            deleted = client.delete(f"/sessions/{session_id}")
            assert deleted.status_code == 204
            assert client.get(f"/sessions/{session_id}/messages").status_code == 404
            try:
                store.get_session(UUID(session_id))
            except SessionNotFoundError:
                pass
            else:
                raise AssertionError("Deleted session remained in PostgreSQL.")
            session_id = None

        print("Chat API PostgreSQL integration checks passed.")
        print("Session creation, user/assistant persistence, citations, and history passed.")
        print("Conversation memory reached the answerer as a separate bounded context.")
        print("Stale revisions return 409 without generating another answer.")
        print("Deleting a session removes it and history requests return 404.")
    finally:
        if session_id is not None:
            try:
                store.delete_session(UUID(session_id))
            except SessionNotFoundError:
                pass
        app.dependency_overrides.clear()


if __name__ == "__main__":
    main()
