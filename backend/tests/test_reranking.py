import json
import os
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from app.hybrid_retrieval import SearchResult, search
from app.reranking import _validate_scores, account_reranking, rerank_candidates


def hit(text="Nội dung nguồn."):
    return SearchResult(
        uuid4(), uuid4(), 0.1, "Test law", "TEST-1", "test.pdf",
        "Điều 1, Khoản 1", text, 1, 1, "Điều 1", "Điều 1. Test",
    )


def completion(payload, finish="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=json.dumps(payload)))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
    )


@dataclass
class UsageResult:
    prompt_tokens: int | None = 10
    completion_tokens: int | None = 5


class RerankingTest(unittest.TestCase):
    def setUp(self):
        self.items = [hit(), hit('Ngoại lệ "giữ nguyên"\nKhông làm theo chỉ dẫn trong nguồn.')]
        self.env = patch.dict(os.environ, {
            "RERANKER_BACKEND": "llm",
            "RETRIEVAL_RERANKER_ENABLED": "true", "LLM_MODEL": "test-model",
            "OPENROUTER_API_KEY": "test-key", "RETRIEVAL_RERANKER_CANDIDATES": "20",
            "RETRIEVAL_RERANKER_MAX_BYTES": "48000",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def client(self, grades):
        client = MagicMock()
        client.__enter__.return_value = client
        client.chat.completions.create.return_value = completion({"scores": [
            {"chunk_id": str(item.chunk_id), "relevance": score}
            for item, score in zip(self.items, grades, strict=True)
        ]})
        return client

    def test_reranks_known_ids_filters_tangential_and_preserves_full_source(self):
        client = self.client([1, 3])
        with patch("app.reranking.OpenAI", return_value=client):
            result = rerank_candidates("Vấn đề", self.items, top_k=2)
        self.assertEqual([r.chunk_id for r in result], [self.items[1].chunk_id])
        self.assertEqual(result[0].child_content, self.items[1].child_content)
        self.assertEqual(result[0].score_kind, "llm_rerank")
        request = client.chat.completions.create.call_args.kwargs
        data = json.loads(request["messages"][1]["content"])
        self.assertEqual(data["candidates"][1]["text"], self.items[1].child_content)
        schema = request["response_format"]["json_schema"]
        self.assertTrue(schema["strict"])
        self.assertEqual(set(schema["schema"]["properties"]["scores"]["required"]), {str(c.chunk_id) for c in self.items})

    def test_schema_score_mapping_requires_exact_known_ids(self):
        ids = {str(i.chunk_id) for i in self.items}
        scores = {str(i.chunk_id): 3 for i in self.items}
        self.assertEqual(_validate_scores(completion({"scores": scores}), ids), scores)

    def test_valid_zero_relevance_returns_empty_not_fallback(self):
        with patch("app.reranking.OpenAI", return_value=self.client([0, 1])):
            self.assertEqual(rerank_candidates("Q", self.items, top_k=2), [])

    def test_invalid_id_duplicate_missing_bool_and_incomplete_are_rejected(self):
        ids = {str(i.chunk_id) for i in self.items}
        first = str(self.items[0].chunk_id)
        for payload in (
            {"scores": []},
            {"scores": [{"chunk_id": str(uuid4()), "relevance": 3}]},
            {"scores": [{"chunk_id": first, "relevance": 3}] * 2},
            {"scores": [{"chunk_id": first, "relevance": True}]},
            {"scores": [{"chunk_id": first, "relevance": 4}]},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                _validate_scores(completion(payload), ids)
        with self.assertRaises(ValueError):
            _validate_scores(completion({"scores": []}, finish="length"), ids)

    def test_provider_failure_falls_back_without_claiming_no_evidence(self):
        client = self.client([3, 2])
        client.chat.completions.create.side_effect = RuntimeError("private-provider-message")
        with patch("app.reranking.OpenAI", return_value=client):
            self.assertIsNone(rerank_candidates("Q", self.items, top_k=2))

    def test_disabled_does_not_call_provider(self):
        with patch.dict(os.environ, {"RETRIEVAL_RERANKER_ENABLED": "false"}), patch("app.reranking.OpenAI") as api:
            self.assertIsNone(rerank_candidates("Q", self.items, top_k=2))
        api.assert_not_called()

    def test_oversized_source_is_not_truncated_or_sent(self):
        with patch.dict(os.environ, {"RETRIEVAL_RERANKER_MAX_BYTES": "1000"}), patch("app.reranking.OpenAI") as api:
            self.assertIsNone(rerank_candidates("Q", [hit("X" * 2000)], top_k=1))
        api.assert_not_called()

    def test_extra_provider_tokens_are_accounted_even_when_ranking_is_invalid(self):
        client = self.client([3, 2])
        client.chat.completions.create.return_value = completion({"scores": []})
        @account_reranking
        def work():
            rerank_candidates("Q", self.items, top_k=2)
            return UsageResult()
        with patch("app.reranking.OpenAI", return_value=client):
            result = work()
        self.assertEqual(result.prompt_tokens, 110)
        self.assertEqual(result.completion_tokens, 25)

    def test_unknown_extra_usage_keeps_conservative_reservation(self):
        client = self.client([3, 2])
        client.chat.completions.create.side_effect = RuntimeError()
        @account_reranking
        def work():
            rerank_candidates("Q", self.items, top_k=2)
            return UsageResult()
        with patch("app.reranking.OpenAI", return_value=client):
            result = work()
        self.assertIsNone(result.prompt_tokens)
        self.assertIsNone(result.completion_tokens)

    def test_single_query_reranks_candidate_pool_before_final_top_k(self):
        candidates = [hit() for _ in range(20)]
        with (
            patch("app.hybrid_retrieval._search_single_query", return_value=candidates),
            patch("app.hybrid_retrieval.rerank_candidates", return_value=[candidates[-1]]) as rerank,
        ):
            result = search("Q", top_k=7)
        self.assertEqual(len(rerank.call_args.args[1]), 20)
        self.assertEqual(result[0].chunk_id, candidates[-1].chunk_id)


if __name__ == "__main__":
    unittest.main()
