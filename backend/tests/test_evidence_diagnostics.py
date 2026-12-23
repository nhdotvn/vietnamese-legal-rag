import json
import logging
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from app.evidence import (
    _Child, _Document, _Parent, _as_evidence_item, _render,
    build_evidence_context,
    evidence_payload,
)
from app.observability import JsonFormatter
from app.scenario_answering import PlannedIssue
from scripts.diagnose_situation import diagnose


class EvidenceDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        doc = _Document(uuid4(), "Test law", "TEST-1", "test.pdf")
        parent = _Parent(uuid4(), doc.id, "Điều 1", "Điều 1. Test")
        self.children = [
            _Child(uuid4(), parent.id, doc.id, i, f"Khoản {i}", text,
                   1, 1, doc, parent)
            for i, text in enumerate(("Nguồn một.", "Nguồn dài. " * 100, "Nguồn ba."), 1)
        ]
        self.metadata = {
            child.id: (1.0 / i, "rrf", i)
            for i, child in enumerate(self.children, 1)
        }
        item = _as_evidence_item(self.children[0], self.metadata)
        self.first_bytes = len(_render([item]).encode("utf-8"))

    def build(self, budget):
        with (
            patch("app.evidence._database_dependencies", return_value=(object(), object(), object())),
            patch("app.evidence.eligible_documents", return_value={self.children[0].document_id: None}),
            patch("app.evidence.Session", return_value=MagicMock()),
            patch("app.evidence._load_retrieval_children", return_value=(self.children, self.metadata)),
            patch("app.evidence._load_article_context", return_value=([], ())),
        ):
            return build_evidence_context("Điều kiện giao dịch?", (), max_token_upper_bound=budget)

    def test_trace_reproduces_stop_on_large_chunk_without_changing_policy(self):
        context = self.build(self.first_bytes)
        self.assertEqual(context.status, "partial_context_limit")
        self.assertEqual([i.chunk_id for i in context.items], [self.children[0].id])
        self.assertEqual(context.omitted_chunk_ids, tuple(c.id for c in self.children[1:]))
        self.assertEqual(
            [c.reason for c in context.selection_trace],
            ["selected", "exceeds_budget", "after_budget_stop"],
        )
        self.assertEqual(context.token_upper_bound, self.first_bytes)
        self.assertEqual(context.selection_trace[0].retrieval_rank, 1)
        self.assertEqual(context.selection_trace[0].origin, "retrieval")
        self.assertGreater(context.selection_trace[0].rendered_bytes, context.selection_trace[0].text_bytes)

    def test_trace_accounts_for_all_candidates_and_utf8_bytes(self):
        context = self.build(12000)
        self.assertEqual(context.status, "ready")
        self.assertFalse(context.omitted_chunk_ids)
        self.assertTrue(all(c.selected for c in context.selection_trace))
        self.assertEqual(
            context.token_upper_bound,
            sum(c.rendered_bytes for c in context.selection_trace),
        )
        self.assertEqual(context.selection_trace[0].text_bytes, len(self.children[0].content.encode("utf-8")))

    def test_compact_evidence_round_trips_text_ids_and_source_metadata(self):
        context = self.build(12000)
        items = list(context.items)
        other = replace(
            items[0], chunk_id=uuid4(), document_id=uuid4(), parent_id=uuid4(),
            document_title="Other law", article_label="Điều 2",
            article_heading="Điều 2. Other", child_label="Điều 2, Khoản 1",
            text='Dữ liệu "trích dẫn"\nNgoại lệ giữ nguyên.', page_start=2, page_end=3,
        )
        items.append(other)
        payload = json.loads(_render(items))
        self.assertEqual(len(payload["documents"]), 2)
        self.assertEqual(len(payload["articles"]), 2)
        for chunk, item in zip(payload["chunks"], items, strict=True):
            article = payload["articles"][chunk["article"]]
            document = payload["documents"][article["document"]]
            self.assertEqual(chunk["text"], item.text)
            self.assertEqual(chunk["chunk_id"], str(item.chunk_id))
            self.assertEqual(article["heading"], item.article_heading)
            self.assertEqual(document["title"], item.document_title)
            self.assertEqual(document["number"], item.document_number)
            if item.child_label.startswith(item.article_label + ", "):
                self.assertEqual(article["label"] + ", " + chunk["clause"], item.child_label)
            else:
                self.assertEqual(chunk["clause"], item.child_label)
        self.assertEqual(payload["chunks"][-1]["pages"], [2, 3])
        self.assertEqual(evidence_payload(items), payload)

    def test_first_chunk_over_budget_is_still_blocked(self):
        context = self.build(1)
        self.assertEqual(context.status, "context_limit_reached")
        self.assertFalse(context.items)
        self.assertEqual(len(context.selection_trace), len(self.children))
        self.assertEqual(context.selection_trace[0].reason, "exceeds_budget")

    def test_sibling_clause_stays_with_best_article_before_other_hits(self):
        first = self.children[0]
        sibling = replace(self.children[2], sequence=2)
        other = replace(self.children[1], parent_id=uuid4(), sequence=3)
        with (
            patch("app.evidence._database_dependencies", return_value=(object(), object(), object())),
            patch("app.evidence.eligible_documents", return_value={self.children[0].document_id: None}),
            patch("app.evidence.Session", return_value=MagicMock()),
            patch("app.evidence._load_retrieval_children", return_value=([first, other], self.metadata)),
            patch("app.evidence._load_sibling_children", return_value=[sibling]),
            patch("app.evidence._load_article_context", return_value=([], ())),
        ):
            context = build_evidence_context("Điều kiện giao dịch?", (), expand_retrieved_article_siblings=True)
        self.assertEqual([i.chunk_id for i in context.items], [first.id, sibling.id, other.id])

    def test_public_log_contains_counts_but_no_source_text_or_credentials(self):
        record = logging.LogRecord("test", logging.INFO, "", 0, "private text", (), None)
        record.event = "evidence.selection"
        record.fields = {
            "evidence_status": "partial_context_limit", "candidate_count": 3,
            "context_bytes": 12000, "context_limit_bytes": 12000,
            "omitted_evidence_count": 1, "issue_index": 2,
            "source_text": self.children[0].content, "api_key": "private-key",
        }
        payload = json.loads(JsonFormatter().format(record))
        self.assertEqual(payload["candidate_count"], 3)
        self.assertEqual(payload["issue_index"], 2)
        self.assertNotIn("source_text", payload)
        self.assertNotIn("private-key", json.dumps(payload))

    def test_diagnostic_uses_shared_evidence_path_and_never_generates_an_answer(self):
        context = self.build(self.first_bytes)
        with (
            patch("app.scenario_answering._provider_settings", return_value=("model", "private-key", "https://example.test")),
            patch("app.scenario_answering._request_issue_plan"),
            patch("app.scenario_answering._parse_issue_plan", return_value=(PlannedIssue("q", "search"),)),
            patch("app.scenario_answering.retrieve_issue_evidence", return_value=("search", (), context)) as retrieve,
            patch("app.answering._request_completion") as generate,
            patch("app.answering._request_support_verification") as verify,
        ):
            report = diagnose("Tình huống do người dùng cung cấp.")
        retrieve.assert_called_once()
        generate.assert_not_called()
        verify.assert_not_called()
        self.assertFalse(report["answer_stage_requested"])
        self.assertFalse(report["policy_changed"])
        issue = report["issues"][0]
        self.assertEqual(issue["omitted_count"], 2)
        self.assertEqual(issue["candidate_count"], 3)
        encoded = json.dumps(report, default=str)
        self.assertNotIn(self.children[0].content, encoded)
        self.assertNotIn("private-key", encoded)

    def test_answer_diagnostic_uses_same_context_and_preserves_verifier_failure(self):
        from app.answering import _result
        context = self.build(12000)
        rejected = _result(
            "insufficient_evidence", "Refused", context,
            model="model", error_code="unsupported_legal_claims",
        )
        with (
            patch("app.scenario_answering._provider_settings", return_value=("model", "key", "url")),
            patch("app.scenario_answering._request_issue_plan"),
            patch("app.scenario_answering._parse_issue_plan", return_value=(PlannedIssue("question", "search"),)),
            patch("app.scenario_answering.retrieve_issue_evidence", return_value=("query", (), context)) as retrieve,
            patch("app.answering.answer_from_context", return_value=rejected) as answer,
        ):
            report = diagnose("Tình huống.", with_answer=True)
        retrieve.assert_called_once()
        answer.assert_called_once()
        self.assertIs(answer.call_args.args[1], context)
        self.assertTrue(answer.call_args.kwargs["scenario"])
        self.assertIn("Tình huống do người dùng nêu: Tình huống.", answer.call_args.args[0])
        self.assertTrue(report["answer_stage_requested"])
        issue = report["issues"][0]
        self.assertEqual(issue["evidence_status"], "ready")
        self.assertEqual(issue["answer_result"]["error_code"], "unsupported_legal_claims")
        self.assertEqual(issue["answer_result"]["status"], "insufficient_evidence")

    def test_diagnostic_keeps_multiple_issue_reports_separate(self):
        context = self.build(self.first_bytes)
        with (
            patch("app.scenario_answering._provider_settings", return_value=("model", "key", "url")),
            patch("app.scenario_answering._request_issue_plan"),
            patch("app.scenario_answering._parse_issue_plan", return_value=(PlannedIssue("q1", "s1"), PlannedIssue("q2", "s2"))),
            patch("app.scenario_answering.retrieve_issue_evidence", side_effect=[("s1", (), context), ("s2", (), replace(context, status="ready"))]),
        ):
            report = diagnose("Hai vấn đề.")
        self.assertEqual([i["index"] for i in report["issues"]], [1, 2])
        self.assertEqual([i["evidence_status"] for i in report["issues"]], ["partial_context_limit", "ready"])


if __name__ == "__main__":
    unittest.main()
