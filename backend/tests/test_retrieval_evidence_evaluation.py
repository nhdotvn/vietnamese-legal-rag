import copy
import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from app.hybrid_retrieval import search
from app.retrieval_trace import capture_retrieval_trace, record_ranking, record_retrieval
from app.scenario_answering import PlannedIssue
from scripts.evaluate_retrieval_evidence import (
    case_metrics, coverage, evaluation_tasks, explain_missing, fatal_provider_failure,
    retrieve_pair, safe_provider_error, validate_dataset,
)
from tests import test_reranking as fixtures

hit = fixtures.hit
completion = fixtures.completion


class RetrievalEvidenceEvaluationTest(unittest.TestCase):
    def test_retry_skips_successes_keeps_repeat_ids_and_unattempted_tasks(self):
        cases = [{"id": "a"}, {"id": "b"}]
        tasks = evaluation_tasks(cases, [True], 2)
        previous = {"tasks": tasks, "results": [
            {"file": tasks[0]["file"], "metrics": {}},
            {"file": tasks[1]["file"], "error_type": "PermissionDeniedError"},
        ]}
        pending = evaluation_tasks(cases, [True], 2, previous)
        self.assertEqual(pending, tasks[1:])
        self.assertEqual(pending[0]["repeat"], 2)

    def test_retry_reads_original_manifest_and_does_not_repeat_paid_successes(self):
        previous = {"results": [
            {"file": "a_fixed_1.json", "id": "a", "path": "fixed_queries", "metrics": {}},
            {"file": "a_planned_2.json", "id": "a", "path": "planner_retrieval", "error_type": "PermissionDeniedError"},
        ]}
        self.assertEqual(evaluation_tasks([{"id": "a"}], [False, True], 1, previous), [
            {"id": "a", "planned": True, "repeat": 2, "file": "a_planned_2.json"}])

    def test_provider_error_redacts_secret_and_management_url(self):
        exc = RuntimeError("not used")
        exc.status_code = 403
        exc.body = {"error": {"code": 403, "message": "Key limit exceeded secret-key-123 https://provider.test/keys/private-id $0.10 of $0.10 used"}}
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "secret-key-123"}):
            report = safe_provider_error(exc)
        self.assertEqual(report["status_code"], 403)
        self.assertNotIn("secret-key-123", json.dumps(report))
        self.assertNotIn("private-id", json.dumps(report))
        self.assertIn("$0.10 of $0.10", report["provider_message"])

    def test_access_failure_stops_batch_even_when_reranker_fell_back(self):
        self.assertTrue(fatal_provider_failure({"provider_error": {"status_code": 403}}))
        self.assertTrue(fatal_provider_failure({"issues": [{"trace": [
            {"stage": "rerank", "outcome": "fallback", "exception_type": "PermissionDeniedError"}]}]}))
        self.assertFalse(fatal_provider_failure({"provider_error": {"status_code": 500}}))

    def test_disabled_trace_does_not_serialize_or_log_source(self):
        with patch("app.retrieval_trace.asdict", side_effect=AssertionError("must not serialize")):
            record_ranking("pool", [hit("private-source")])

    def test_capture_is_nested_and_restored_after_exception(self):
        with capture_retrieval_trace() as outer:
            record_retrieval("outer")
            with self.assertRaises(ValueError), capture_retrieval_trace() as inner:
                record_retrieval("inner")
                raise ValueError()
            record_retrieval("restored")
        self.assertEqual([row["stage"] for row in outer], ["outer", "restored"])
        self.assertEqual([row["stage"] for row in inner], ["inner"])

    def test_recall_deduplicates_and_missing_gold_is_not_a_pass(self):
        self.assertEqual(coverage(["a", "b"], ["x", "a", "a"]), {
            "expected_count": 2, "found_count": 1, "recall": 0.5,
            "reciprocal_rank": 0.5, "missing_ids": ["b"], "all_required_present": False})
        self.assertIsNone(coverage([], ["x"])["recall"])

    def test_gold_rejects_changed_content_label_and_non_ready_document(self):
        snapshot = {"sha256": "hash", "documents": [{"id": "doc", "ingestion_status": "ready"}],
                    "chunks": [{"id": "child", "document_id": "doc", "parent_id": "parent",
                                "citation_label": "Điều 1", "content": "source"}]}
        source = {"chunk_id": "child", "document_id": "doc", "label": "Điều 1",
                  "text_sha256": hashlib.sha256(b"source").hexdigest()}
        dataset = {"corpus_sha256": "hash", "cases": [{"id": "case", "split": "holdout",
                   "scope": "in_corpus", "question": "q", "issues": [{"expected_sources": [source]}]}]}
        validate_dataset(dataset, snapshot)
        for field in ("text_sha256", "label", "document_id"):
            changed = copy.deepcopy(dataset)
            changed["cases"][0]["issues"][0]["expected_sources"][0][field] = "changed"
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_dataset(changed, snapshot)
        snapshot["documents"][0]["ingestion_status"] = "indexing"
        with self.assertRaises(ValueError):
            validate_dataset(dataset, snapshot)

    def test_pair_reuses_production_pool_without_second_search_or_rerank(self):
        items = [hit() for _ in range(9)]
        context = SimpleNamespace(status="ready", token_upper_bound=100, max_token_upper_bound=12000,
                                  items=(), selection_trace=())
        def retrieve(*args, **kwargs):
            record_ranking("pool", items)
            record_ranking("selected", [items[-1]])
            return "q", (), context
        with (
            patch("app.scenario_answering.retrieve_issue_evidence", side_effect=retrieve) as production,
            patch("app.evidence.build_evidence_context", return_value=context) as build,
            patch("app.hybrid_retrieval.search", side_effect=AssertionError("second search")),
            patch("app.reranking.OpenAI", side_effect=AssertionError("second rerank")),
        ):
            report = retrieve_pair(PlannedIssue("q", "search"), "situation")
        production.assert_called_once()
        self.assertEqual([item.chunk_id for item in build.call_args.args[1]], [item.chunk_id for item in items[:7]])
        self.assertEqual(report["on"]["hit_ids"], [str(items[-1].chunk_id)])
        self.assertEqual(len(report["off"]["hit_ids"]), 7)

    def test_partial_context_is_not_usable_and_direct_lookup_has_no_ranking_metric(self):
        case = {"issues": [{"expected_sources": [{"chunk_id": "a", "label": "source"}]}]}
        evidence = {"status": "partial_context_limit", "items": [{"chunk_id": "a"}], "selection_trace": []}
        issue = {"trace": [], "direct_article_lookup": True,
                 "on": {"hit_ids": [], "evidence": evidence}, "off": {"hit_ids": [], "evidence": evidence}}
        metrics = case_metrics(case, [issue])
        self.assertEqual(metrics["on"]["selected_evidence"]["recall"], 1)
        self.assertEqual(metrics["on"]["usable_evidence"]["recall"], 0)
        self.assertIn("not_applicable", metrics["pool"])
        self.assertEqual(explain_missing(case, [issue], metrics)[0]["first_observed_loss"], "evidence_gate_blocked")

    def test_threshold_loss_and_input_cap_are_distinguishable(self):
        case = {"issues": [{"expected_sources": [{"chunk_id": "a", "label": "source"}]}]}
        evidence = {"status": "no_evidence", "items": [], "selection_trace": []}
        issue = {"trace": [{"stage": "pool", "candidates": [{"chunk_id": "a"}]},
                            {"stage": "rerank_input", "candidates": [{"chunk_id": "a"}]},
                            {"stage": "rerank", "scores": {"a": 1}, "outcome": "ranked"}],
                 "direct_article_lookup": False, "on": {"hit_ids": [], "evidence": evidence},
                 "off": {"hit_ids": [], "evidence": evidence}}
        metrics = case_metrics(case, [issue])
        self.assertEqual(explain_missing(case, [issue], metrics)[0]["first_observed_loss"], "rerank_score_below_threshold")
        issue["trace"][1]["candidates"] = []
        issue["trace"][2]["scores"] = {}
        self.assertEqual(explain_missing(case, [issue], metrics)[0]["first_observed_loss"], "rerank_input_cap_or_budget")

    def test_multi_query_trace_keeps_pure_fusion_and_reserved_pool_separate(self):
        first, second = [hit() for _ in range(8)], [hit() for _ in range(8)]
        with (
            patch("app.hybrid_retrieval.document_filter"),
            patch("app.retrieval.embed_texts", return_value=[[1.], [2.]]),
            patch("app.hybrid_retrieval._search_single_query", side_effect=lambda q, **kw: first if q == "q" else second),
            capture_retrieval_trace() as trace,
        ):
            search("q", query_variants=["variant"], rerank=False)
        self.assertEqual(len([row for row in trace if row["stage"] == "query"]), 2)
        pool = next(row for row in trace if row["stage"] == "pool")
        self.assertEqual(pool["candidates"][0]["chunk_id"], first[0].chunk_id)
        self.assertEqual(pool["candidates"][1]["chunk_id"], second[0].chunk_id)
        self.assertEqual(len(pool["candidates"]), 16)


class RerankTraceTest(unittest.TestCase):
    setUp = fixtures.RerankingTest.setUp
    client = fixtures.RerankingTest.client

    def test_candidate_cap_records_excluded_gold_without_rewriting_source(self):
        items = [hit() for _ in range(25)]
        client = self.client([3, 2])
        client.chat.completions.create.return_value = completion({"scores": {str(item.chunk_id): 3 for item in items[:20]}})
        with patch("app.hybrid_retrieval._search_single_query", return_value=items), patch("app.reranking.OpenAI", return_value=client), capture_retrieval_trace() as trace:
            search("q", top_k=7)
        pool = next(row for row in trace if row["stage"] == "rerank_input")
        self.assertEqual(len(pool["candidates"]), 20)
        self.assertEqual(pool["excluded_ids"], [str(item.chunk_id) for item in items[20:]])
        self.assertEqual(pool["candidates"][0]["child_content"], items[0].child_content)
    def test_invalid_id_fallback_preserves_top_k_and_captures_usage(self):
        client = self.client([3, 2])
        client.chat.completions.create.return_value = completion({"scores": {str(uuid4()): 3}})
        with patch("app.hybrid_retrieval._search_single_query", return_value=self.items), patch("app.reranking.OpenAI", return_value=client), capture_retrieval_trace() as trace:
            result = search("q", top_k=2)
        self.assertEqual([row.chunk_id for row in result], [row.chunk_id for row in self.items])
        self.assertEqual(next(row for row in trace if row["stage"] == "rerank")["error_code"], "rerank_ids")
        self.assertEqual(next(row for row in trace if row["stage"] == "rerank_usage")["prompt_tokens"], 100)

    def test_provider_failure_fallback_retains_expected_source(self):
        client = self.client([3, 2])
        client.chat.completions.create.side_effect = RuntimeError("private")
        with patch("app.hybrid_retrieval._search_single_query", return_value=self.items), patch("app.reranking.OpenAI", return_value=client), capture_retrieval_trace() as trace:
            result = search("q", top_k=2)
        self.assertEqual(result, self.items)
        self.assertEqual(next(row for row in trace if row["stage"] == "rerank")["outcome"], "fallback")
        self.assertNotIn("private", json.dumps(trace, default=str))

    def test_long_source_is_not_truncated_and_budget_fallback_retains_gold(self):
        items = [hit("X" * 3000)]
        with patch.dict("os.environ", {"RETRIEVAL_RERANKER_MAX_BYTES": "1000"}), patch("app.hybrid_retrieval._search_single_query", return_value=items), patch("app.reranking.OpenAI") as api, capture_retrieval_trace() as trace:
            result = search("q", top_k=1)
        api.assert_not_called()
        self.assertEqual(result[0].child_content, "X" * 3000)
        self.assertEqual(next(row for row in trace if row["stage"] == "rerank")["error_code"], "rerank_input_budget")


if __name__ == "__main__":
    unittest.main()
