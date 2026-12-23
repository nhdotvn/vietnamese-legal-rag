import unittest
from unittest.mock import patch

from app import scenario_answering as rag
from test_scenario_answering import _completion


class PlannerTests(unittest.TestCase):
    def test_schema(self):
        issues = [dict(question=str(i), search_query="query") for i in range(3)]
        self.assertEqual(len(rag._parse_issue_plan(_completion(dict(issues=issues)))), 3)
        for invalid in ([], issues * 2, [dict(issues[0], clarification_codes=["unknown"])],
                        [dict(issues[0], clarification_codes=["age"] * 4)], [dict(issues[0], answer="draft")]):
            with self.assertRaises(rag._InvalidIssuePlan):
                rag._parse_issue_plan(_completion(dict(issues=invalid)))

    def test_missing_and_conflict(self):
        issues = [dict(question=str(i), search_query="query", clarification_codes=[code])
                  for i, code in enumerate(["age", "conflicting_facts", "missing_fact"])]
        with patch.object(rag, "_provider_settings", return_value=("m", "k", "url")), \
                patch.object(rag, "_request_issue_plan", return_value=_completion(dict(issues=issues))), \
                patch.object(rag, "retrieve_issue_evidence") as retrieve:
            result = rag.answer_situation("test")
        retrieve.assert_not_called()
        self.assertEqual(result.status, "needs_clarification")
        for phrase in ("Độ tuổi", "mâu thuẫn", "còn thiếu"):
            self.assertIn(phrase, result.answer)
