import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from app import answering, scenario_answering as rag
from test_scenario_answering import _completion, _context


class VerificationTests(unittest.TestCase):
    def test_wrong_source_and_inconsistent_check(self):
        ctx = _context(uuid4(), "test")
        draft = _completion(dict(status="answered", answer="draft", citations=[dict(chunk_id=str(uuid4()))]))
        result = answering._validate_completion(draft, ctx, "model")
        self.assertEqual(result.status, "invalid_model_output")
        self.assertFalse(result.answer or result.citations)
        check = answering._validate_support_completion(_completion(dict(supported=True, unsupported_claims=["x"])))
        self.assertIsNone(check.supported)

    @patch.dict(os.environ, LLM_MODEL="model", OPENROUTER_API_KEY="test")
    def test_only_verified_part_survives(self):
        key = uuid4()
        ctx = _context(key, "Nguồn")
        def draft(text):
            return _completion(dict(status="answered", answer=text, citations=[dict(chunk_id=str(key))]))
        with patch.object(answering, "_request_completion", side_effect=[draft("Đạt"), draft("Sai"), draft("Sai")]), \
                patch.object(answering, "_request_support_verification",
                             side_effect=[_completion(dict(supported=x)) for x in (True, False, False)]):
            results = tuple(rag.SituationIssueResult(i, "Q", "q", answering.answer_from_context("Q", ctx, scenario=True))
                            for i in (1, 2))
        self.assertEqual(rag._status(results), "partially_answered")
        self.assertIn("Đạt", rag._render_answer(results))
        self.assertNotIn("Sai", rag._render_answer(results))
        self.assertFalse(results[1].result.citations)
        self.assertEqual(results[1].result.error_code, "unsupported_legal_claims_after_repair")
