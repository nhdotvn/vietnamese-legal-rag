import os
import unittest
from unittest.mock import patch
import httpx
from test_reranking import hit
from app.hybrid_retrieval import search
from app.retrieval_trace import capture_retrieval_trace
from app.observability import deadline


class TEITest(unittest.TestCase):
    def setUp(self):
        self.items = [hit(f"Đoạn {i}") for i in range(20)]
        self.enterContext(
            patch.dict(
                os.environ,
                dict(
                    RERANKER_BACKEND="tei",
                    TEI_MIN_SCORE="0.5",
                    RETRIEVAL_RERANKER_ENABLED="true",
                    RETRIEVAL_RERANKER_CANDIDATES="20",
                ),
            )
        )
        self.enterContext(patch("app.hybrid_retrieval._search_single_query", return_value=self.items))
        self.post = self.enterContext(patch("app.tei.httpx.post"))
        self.trace = self.enterContext(capture_retrieval_trace())

    def respond(self, data):
        self.post.return_value = httpx.Response(
            200, json=data, request=httpx.Request("POST", "http://localhost/rerank")
        )

    def test_rank_top_seven(self):
        self.respond([dict(index=i, score=i / 20) for i in reversed(range(20))])
        found = search("query", top_k=7)
        self.assertEqual([x.chunk_id for x in found], [x.chunk_id for x in self.items[::-1][:7]])
        self.assertEqual(found[0].child_content, "Đoạn 19")
        self.assertEqual(len(self.post.call_args.kwargs["json"]["texts"]), 20)

    def test_no_relevance_does_not_restore_pool(self):
        self.respond([dict(index=i, score=0.1) for i in range(20)])
        self.assertEqual(search("query", top_k=7), [])

    def test_timeout_preserves_rrf_and_trace(self):
        self.post.side_effect = httpx.ReadTimeout("timeout")
        self.assertEqual(search("query", top_k=7), self.items[:7])
        self.assertTrue(
            any(e.get("outcome") == "fallback" and e.get("error_code") == "tei_timeout" for e in self.trace)
        )
        with deadline(-1), self.assertRaises(TimeoutError):
            search("query")

    def test_malformed_fallback(self):
        for data in ([], [dict(index=0, score=0.9)] * 20, [dict(index=i, score=2) for i in range(20)]):
            self.respond(data)
            self.assertEqual(search("query", top_k=7), self.items[:7])
