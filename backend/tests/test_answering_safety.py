import json
import os
import unittest
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from app.answering import (
    CLARIFICATION_CODE_TEMPLATES, _request_completion, _request_support_verification,
    _render_clarification_answer, _validate_completion, _validate_support_completion, answer_from_context,
)
from scripts.evaluate_answering_contexts import capture_answer_pipeline, context_from_snapshot, run_case
from tests import test_answering as fixtures


class AnsweringSafetyTest(unittest.TestCase):
    setUpFixture = fixtures.AnsweringTest.setUp
    completion = fixtures.AnsweringTest._completion

    def setUp(self):
        self.setUpFixture()
        env = patch.dict(os.environ, {"LLM_MODEL": "test-model", "OPENROUTER_API_KEY": "private-test-key"})
        env.start()
        self.addCleanup(env.stop)

    def answered(self):
        return self.completion({"status": "answered", "answer": self.text,
                                "citations": [{"chunk_id": str(self.chunk_id)}], "clarification_codes": []})

    def clarification(self, code="authority"):
        return self.completion({"status": "needs_clarification", "answer": "ignore model prose",
                                "citations": [], "clarification_codes": [code]})

    def supported(self):
        return self.completion({"supported": True, "issues": []})

    def unsupported(self, code="irrelevant_clarification"):
        return self.completion({"supported": False, "issues": [
            {"reason_code": code, "claim": "Đại diện hoặc ủy quyền không liên quan dữ kiện tuổi.",
             "source_ids": [str(self.chunk_id)]}]})

    def test_irrelevant_clarification_is_repaired_and_verified_before_returning(self):
        with patch("app.answering._request_completion", side_effect=[self.clarification(), self.answered()]) as generate, patch("app.answering._request_support_verification", side_effect=[self.unsupported(), self.supported()]) as verify:
            result = answer_from_context("Người đủ 18 tuổi có thành niên không?", self.context, scenario=True)
        self.assertEqual(result.status, "answered")
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(verify.call_args_list[0].args[1].status, "needs_clarification")
        self.assertIn("irrelevant_clarification", generate.call_args_list[1].args[0])
        self.assertEqual(result.citations[0].quote, self.text)

    def test_repair_cannot_escape_verifier_by_changing_to_clarification(self):
        with patch("app.answering._request_completion", side_effect=[self.answered(), self.clarification()]), patch("app.answering._request_support_verification", side_effect=[self.unsupported("unsupported_legal_claim"), self.unsupported()]) as verify:
            result = answer_from_context("Người đủ 18 tuổi có thành niên không?", self.context, scenario=True)
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.error_code, "unsupported_legal_claims_after_repair")
        self.assertFalse(result.citations)
        self.assertNotIn("được ủy quyền", result.answer)

    def test_relevant_clarification_is_verified_and_backend_owned(self):
        with patch("app.answering._request_completion", return_value=self.clarification("age")), patch("app.answering._request_support_verification", return_value=self.supported()) as verify:
            result = answer_from_context("Người này có thành niên không?", self.context, scenario=True)
        self.assertEqual(result.status, "needs_clarification")
        self.assertIn("Độ tuổi", result.answer)
        self.assertNotIn("ignore model prose", result.answer)
        verify.assert_called_once()

    def test_dispute_question_does_not_invent_boundary_or_limit_resolution_forms(self):
        question = _render_clarification_answer(["land_dispute_proceeding"])
        self.assertNotIn("ranh giới", question)
        self.assertNotIn("tiếp nhận", question)
        question = _render_clarification_answer(["land_dispute_status"])
        self.assertIn("kết quả giải quyết", question)
        self.assertNotIn("bản án", question)

    def test_point_between_clause_and_article_does_not_expand_other_clauses(self):
        extra = replace(self.context.items[0], chunk_id=uuid4(), child_label="Điều 20, Khoản 2", text="Unrelated clause.")
        context = replace(self.context, items=(*self.context.items, extra))
        completion = self.completion({"status": "answered", "answer": "Theo khoản 1 điểm b Điều 20, có quy định được hỏi.",
                                      "citations": [{"chunk_id": str(self.chunk_id)}]})
        result = _validate_completion(completion, context, "model")
        self.assertEqual(result.status, "answered")
        self.assertEqual([c.chunk_id for c in result.citations], [self.chunk_id])

    def test_missing_clause_with_point_still_fails_closed(self):
        completion = self.completion({"status": "answered", "answer": "Theo khoản 99 điểm b Điều 20, có quy định được hỏi.",
                                      "citations": [{"chunk_id": str(self.chunk_id)}]})
        result = _validate_completion(completion, self.context, "model")
        self.assertEqual(result.status, "invalid_model_output")
        self.assertEqual(result.error_code, "citation_reference_unresolved")

    def test_unknown_verifier_source_is_fail_closed_without_repair(self):
        response = self.unsupported()
        data = json.loads(response.choices[0].message.content)
        data["issues"][0]["source_ids"] = [str(uuid4())]
        response.choices[0].message.content = json.dumps(data)
        with patch("app.answering._request_completion", return_value=self.answered()) as generate, patch("app.answering._request_support_verification", return_value=response):
            result = answer_from_context("Câu hỏi.", self.context, scenario=True)
        self.assertEqual(result.status, "invalid_model_output")
        self.assertEqual(result.error_code, "support_unknown_source_id")
        self.assertFalse(result.citations)
        generate.assert_called_once()

    def test_invalid_feedback_shapes_and_contradictory_decisions_are_rejected(self):
        payloads = [
            {"supported": True, "issues": [{"reason_code": "other", "claim": "x", "source_ids": []}]},
            {"supported": False, "issues": []},
            {"supported": False, "issues": [{"reason_code": "execute", "claim": "x", "source_ids": []}]},
            {"supported": False, "issues": [{"reason_code": "other", "claim": "x" * 301, "source_ids": []}]},
            {"supported": False, "issues": [{"reason_code": "other", "claim": "x", "source_ids": [True]}]},
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                check = _validate_support_completion(self.completion(payload), context=self.context)
                self.assertIsNone(check.supported)
                self.assertTrue(check.error_code)

    def test_strict_schemas_bound_codes_ids_and_feedback(self):
        client = fixtures.MagicMock()
        client.__enter__.return_value = client
        client.chat.completions.create.return_value = self.answered()
        with patch("app.answering.OpenAI", return_value=client):
            _request_completion("q", self.context, model="m", api_key="k", base_url="url")
        schema = client.chat.completions.create.call_args.kwargs["response_format"]["json_schema"]
        self.assertTrue(schema["strict"])
        self.assertEqual(schema["schema"]["properties"]["clarification_codes"]["items"]["enum"], sorted(CLARIFICATION_CODE_TEMPLATES))
        self.assertEqual(schema["schema"]["properties"]["citations"]["items"]["properties"]["chunk_id"]["enum"], [str(self.chunk_id)])
        with patch("app.answering.OpenAI", return_value=client):
            _request_support_verification("q", SimpleNamespace(status="needs_clarification", answer="question", citations=()), self.context, model="m", api_key="k", base_url="url")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(json.loads(request["messages"][1]["content"])["answer_status"], "needs_clarification")
        self.assertTrue(request["response_format"]["json_schema"]["strict"])

    def test_private_trace_keeps_draft_and_canonical_citation_without_credentials(self):
        with patch("app.answering._request_completion", return_value=self.answered()), patch("app.answering._request_support_verification", return_value=self.supported()):
            with capture_answer_pipeline() as trace:
                result = answer_from_context("q", self.context, scenario=True)
        self.assertEqual(result.status, "answered")
        encoded = json.dumps(trace, default=str, ensure_ascii=False)
        self.assertIn(self.text, encoded)
        self.assertNotIn("private-test-key", encoded)
        self.assertTrue(any("canonical_answer" in row for row in trace))
        self.assertTrue(any("decision" in row for row in trace))

    def test_frozen_replay_does_not_retrieve_or_write_database(self):
        from app.evidence import _render
        snapshot = {"items": json.loads(json.dumps([asdict(self.context.items[0])], default=str)),
                    "status": "ready", "bytes": len(_render(list(self.context.items)).encode()), "limit_bytes": 12000}
        case = {"id": "case", "question": "q", "issue": "i", "query": "s", "expected_statuses": ["answered"]}
        with patch("app.answering._request_completion", return_value=self.answered()), patch("app.answering._request_support_verification", return_value=self.supported()), patch("app.hybrid_retrieval.search", side_effect=AssertionError("no retrieval")), patch("app.database.engine.connect", side_effect=AssertionError("no DB")):
            report = run_case(case, snapshot)
        self.assertTrue(report["status_matches"])
        snapshot["bytes"] += 1
        with self.assertRaises(ValueError):
            context_from_snapshot(snapshot)


if __name__ == "__main__":
    unittest.main()
