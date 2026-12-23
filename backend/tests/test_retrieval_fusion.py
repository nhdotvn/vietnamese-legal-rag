import unittest
from dataclasses import replace
from threading import Barrier
from unittest.mock import patch
from uuid import UUID

from app.hybrid_retrieval import search, SearchResult
from app.retrieval import RetrievalResult
from app.retrieval_trace import capture_retrieval_trace, record_retrieval


def hit(n, kind=RetrievalResult):
    return kind(
        chunk_id=UUID(int=n),
        parent_id=UUID(int=1000),
        score=0.1,
        document_title="Mẫu",
        document_number="1/2026/QH15",
        source_filename="sample.pdf",
        child_label="Điều 1, Khoản 1",
        child_content="Thử nghiệm",
        page_start=1,
        page_end=1,
        parent_label="Điều 1",
        parent_heading="Điều 1. Mẫu",
    )


class FusionTest(unittest.TestCase):
    def test_parallel_branches_and_deduplication(self):
        barrier = Barrier(2, timeout=3)

        def dense(**kw):
            barrier.wait()
            record_retrieval("dense_probe")
            return [hit(3), replace(hit(3), score=0.9), hit(2)]

        def sparse(**kw):
            barrier.wait()
            return [hit(1), hit(2)]

        with (
            patch("app.hybrid_retrieval.retrieve", dense),
            patch("app.hybrid_retrieval.keyword_retrieve", sparse),
            capture_retrieval_trace() as trace,
        ):
            rows = search("hợp đồng", rerank=False)
        self.assertEqual([r.chunk_id.int for r in rows], [2, 1, 3])
        self.assertAlmostEqual(rows[0].score, 2 / 62)
        self.assertAlmostEqual(rows[-1].score, 1 / 61)
        self.assertEqual((rows[0].vector_rank, rows[0].keyword_rank), (2, 2))
        self.assertIn("dense_probe", [e["stage"] for e in trace])

    def test_union_is_bounded_before_rerank(self):
        for limit in (7, 20):
            sets = [[hit(i, SearchResult) for i in range(n, n + limit)] for n in (1, 20, 40)]
            by_query = dict(zip(("đất", "nhà", "quyền"), sets, strict=True))
            with (
                patch("app.hybrid_retrieval.document_filter"),
                patch("app.retrieval.embed_texts", return_value=[[1.], [2.], [3.]]),
                patch("app.hybrid_retrieval._search_single_query", side_effect=lambda q, **kw: by_query[q]) as retrieve,
                patch("app.hybrid_retrieval.rerank_candidates", return_value=None) as rank,
            ):
                rows = search("đất", top_k=7, candidate_k=limit, query_variants=("ĐẤT", "nhà", "quyền"))
            self.assertEqual(retrieve.call_count, 3)
            pool = rank.call_args.args[1]
            self.assertEqual(len(pool), limit)
            self.assertEqual(len({r.chunk_id for r in pool}), limit)
            self.assertEqual(rows, pool[:7])
        with self.assertRaises(ValueError):
            search("test", candidate_k=21)

    def test_batch_preserves_vectors_context_weights_and_query_order(self):
        from app.observability import deadline, remaining_timeout

        barrier = Barrier(3, timeout=5)
        queries = ["đất", "nhà   ở", "quyền"]
        hits = [[1, 2, 3, 4], [2, 1, 5], [3, 5, 6]]

        def dense(*, question, query_vector, **kwargs):
            index = queries.index(question)
            self.assertEqual(query_vector, [index])
            self.assertLessEqual(remaining_timeout(100), 30)
            barrier.wait()
            record_retrieval("dense_probe", index=index)
            return [hit(n) for n in hits[index]]

        with (
            patch("app.hybrid_retrieval.document_filter"),
            patch("app.retrieval.embed_texts", return_value=[[0], [1], [2]]) as embed,
            patch("app.hybrid_retrieval.retrieve", dense),
            patch("app.hybrid_retrieval.keyword_retrieve", return_value=[]),
            capture_retrieval_trace() as trace,
            deadline(30),
        ):
            rows = search(" đất ", query_variants=("ĐẤT", "nhà   ở", "", "quyền", "NHÀ Ở"), rerank=False)

        embed.assert_called_once_with(queries)
        self.assertEqual([e["query"] for e in trace if e["stage"] == "query"], queries)
        self.assertCountEqual([e["index"] for e in trace if e["stage"] == "dense_probe"], range(3))
        # Primary query weighs twice as much. The first three slots are reserved.
        self.assertEqual([r.chunk_id.int for r in rows], [1, 2, 3, 5, 4, 6])
        self.assertEqual([r.score for r in rows], [
            2 / 61 + 1 / 62, 2 / 62 + 1 / 61, 2 / 63 + 1 / 61,
            1 / 63 + 1 / 62, 2 / 64, 1 / 63,
        ])

    def test_no_embedding_for_keyword_invalid_or_empty_scope(self):
        with (
            patch("app.hybrid_retrieval.document_filter", return_value=None),
            patch("app.retrieval.embed_texts") as embed,
        ):
            for mode in ("keyword", "vector", "hybrid"):
                self.assertEqual(search("đất", mode=mode, query_variants=("nhà",), rerank=False), [])
            with self.assertRaises(ValueError):
                search("đất", mode="unknown", query_variants=("nhà",))
            embed.assert_not_called()

    def test_provider_batch_maps_out_of_order_response_by_index(self):
        import os
        from types import SimpleNamespace
        from app.embedding import EMBEDDING_DIMENSIONS

        queries = ["đất", "nhà"]
        with (
            patch.dict(os.environ, OPENROUTER_API_KEY="stub"),
            patch("app.embedding.OpenAI") as provider,
            patch("app.hybrid_retrieval.document_filter"),
            patch("app.hybrid_retrieval.retrieve") as dense,
        ):
            create = provider.return_value.__enter__.return_value.embeddings.create
            create.return_value = SimpleNamespace(data=[
                SimpleNamespace(index=i, embedding=[float(i)] * EMBEDDING_DIMENSIONS)
                for i in (1, 0)
            ])
            dense.return_value = []
            search(queries[0], query_variants=queries[1:], mode="vector", rerank=False)
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs["input"], queries)
        self.assertCountEqual(
            [(call.kwargs["question"], call.kwargs["query_vector"][0]) for call in dense.call_args_list],
            [("đất", 0.), ("nhà", 1.)],
        )
