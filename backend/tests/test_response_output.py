"""Synthetic completions for complex scenarios, without a provider or private traces."""
import os
import unittest
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app import answering, scenario_answering as rag
from app.auth import CurrentUser, get_current_user
from app.chat_api import get_conversation_store
from app.main import app
from test_chat_api import FakeConversationStore, _parse_sse
from test_conversation_model_output import LAND, _items
from test_scenario_answering import _completion

QUESTION = "Đất của tôi thích dùng vào việc gì cũng được sao?"


@patch.dict(os.environ, LLM_MODEL="fixture", OPENROUTER_API_KEY="fixture")
class DemoOutputTest(unittest.TestCase):
    def setUp(self):
        self.ctx = _items((*LAND, "Điều 5", "Khoản 1", "Đúng mục đích sử dụng đất."))
        self.store = FakeConversationStore()
        user = CurrentUser(uuid4(), "demo@example.com", "user")
        overrides = patch.dict(app.dependency_overrides, {
            get_current_user: lambda: user,
            get_conversation_store: lambda: self.store,
        })
        overrides.start()
        self.addCleanup(overrides.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def generate(self, text, malformed=False):
        draft = _completion(dict(status="answered", answer=text,
                                 citations=[dict(chunk_id=str(self.ctx.items[0].chunk_id))]))
        if malformed:
            draft.choices[0].message.content = '{"answer":"BROKEN'
        with patch.object(answering, "_request_completion", return_value=draft) as generate, \
                patch.object(answering, "_request_support_verification",
                             return_value=_completion(dict(supported=True))) as verify:
            result = answering.answer_from_context(QUESTION, self.ctx)
        self.assertEqual(generate.call_count, 2 if result.error_code == "citation_reference_unresolved" else 1)
        self.assertEqual(verify.call_count, int(result.status == "answered"))
        return result

    def stream(self, result, situation=False):
        sid = self.client.post("/sessions", json={}).json()["id"]
        target = "answer_situation" if situation else "answer_question"
        with patch("app.chat_api." + target, return_value=result):
            response = self.client.post(f"/sessions/{sid}/messages/stream", json={
                "content": QUESTION, "expected_revision": 0, "message_type": "situation" if situation else "question",
            })
        event, turn = _parse_sse(response.text)[-1]
        self.assertEqual(event, "complete")
        self.assertNotIn("BROKEN", response.text)
        self.assertNotIn("Điều 999", response.text)
        saved = self.store.messages[UUID(sid)][-1]
        self.assertEqual(saved.content, turn["assistant_message"]["content"])
        self.assertEqual(len(saved.citations), len(turn["assistant_message"]["citations"]))
        return turn

    def test_invalid_output(self):
        for malformed, code, hint in [(True, "invalid_json", "định dạng"),
                                      (False, "citation_reference_unresolved", "trích dẫn")]:
            with self.subTest(code=code):
                result = self.generate("Theo Điều 999, BROKEN", malformed)
                self.assertEqual(result.status, "invalid_model_output")
                self.assertEqual(result.error_code, code)
                self.assertIsNone(result.answer)
                self.assertFalse(result.citations)
                turn = self.stream(result)
                self.assertEqual(turn["error"]["code"], code)
                self.assertFalse(turn["assistant_message"]["citations"])
                self.assertIn(hint, turn["assistant_message"]["content"])

    def test_valid_and_mixed(self):
        text = "Theo khoản 1 Điều 5, cần sử dụng đất đúng mục đích."
        valid = self.generate(text)
        self.assertEqual(valid.status, "answered")
        turn = self.stream(valid)
        self.assertIn(text, turn["assistant_message"]["content"])
        self.assertEqual(len(turn["assistant_message"]["citations"]), 1)
        invalid = self.generate("Theo Điều 999, BROKEN")
        issues = tuple(rag.SituationIssueResult(i, QUESTION, "đất", r) for i, r in enumerate((valid, invalid), 1))
        mixed = rag.SituationAnswerResult(rag._status(issues), rag._render_answer(issues), issues, "fixture")
        turn = self.stream(mixed, True)
        self.assertEqual(turn["status"], "partially_answered")
        message = turn["assistant_message"]
        self.assertIn(text, message["content"])
        self.assertEqual([c["issue_index"] for c in message["citations"]], [1])
        self.assertFalse(turn["issues"][1]["citations"])
        self.assertIn("trích dẫn", message["content"])
