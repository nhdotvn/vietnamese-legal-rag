import unittest
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from app import scenario_answering as rag
from app.observability import deadline, remaining_timeout
from test_scenario_answering import _completion


class ParallelTests(unittest.TestCase):
    def test_shared_deadline_and_isolation(self):
        barrier = Barrier(3, timeout=2)
        release = Event()
        stopped = Event()
        plan = _completion(dict(issues=[dict(question=q, search_query=q) for q in ("slow", "good", "fail")]))

        def retrieve(issue, **kwargs):
            barrier.wait()
            if remaining_timeout(10) > 1:
                raise AssertionError("missing outer deadline")
            if issue.question == "slow":
                release.wait(3)
                stopped.set()
            if issue.question == "fail":
                raise ValueError("private error")
            return issue.question, (), object()

        answer = rag.AnswerResult("answered", "verified", (), "ready", "model")
        try:
            with patch.object(rag, "_provider_settings", return_value=("model", "key", "url")), \
                    patch.object(rag, "_request_issue_plan", return_value=plan), \
                    patch.object(rag, "retrieve_issue_evidence", side_effect=retrieve), \
                    patch.object(rag, "answer_from_context", return_value=answer), deadline(0.5):
                result = rag.answer_situation("question")
            self.assertFalse(stopped.is_set())
            self.assertEqual(result.status, "partially_answered")
            self.assertEqual([i.result.error_code for i in result.issues], ["issue_timeout", None, "issue_failed"])
            self.assertIn("verified", result.answer)
            self.assertNotIn("private", result.answer)
            self.assertIsNone(result.prompt_tokens)
        finally:
            release.set()
            stopped.wait(1)


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_stages_until_verified(self):
        from app import chat_api

        def process(*args, on_progress):
            on_progress("unverified draft")
            on_progress("verifying_claim_support")
            return SimpleNamespace(model_dump=lambda **kw: {"answer": "verified result"})

        with patch.object(chat_api, "_process_message", side_effect=process):
            response = await chat_api.stream_message(uuid4(), object(), object())
            frames = [frame async for frame in response.body_iterator]
        self.assertEqual(len(frames), 3)
        self.assertIn("verifying_claim_support", frames[1])
        self.assertNotIn("unverified draft", "".join(frames))
        self.assertNotIn("verified result", "".join(frames[:-1]))
        self.assertIn("event: complete", frames[-1])
        self.assertIn("verified result", frames[-1])
