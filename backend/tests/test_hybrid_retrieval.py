import unittest
from unittest.mock import patch
from uuid import uuid4

from app.hybrid_retrieval import SearchResult, search


def _hit(label: str) -> SearchResult:
    return SearchResult(
        chunk_id=uuid4(),
        parent_id=uuid4(),
        score=1.0,
        document_title="Bộ luật Dân sự 2015",
        document_number="91/2015/QH13",
        source_filename="civil.pdf",
        child_label=f"{label}, Khoản 1",
        child_content="Nội dung điều khoản.",
        page_start=1,
        page_end=1,
        parent_label=label,
        parent_heading=f"{label}. Nội dung",
    )


class HybridRetrievalTest(unittest.TestCase):
    def test_multi_query_fusion_preserves_top_hits_from_each_query_angle(self):
        primary = [_hit(f"Điều {n}") for n in range(1, 7)]
        validity = [_hit(f"Điều {n}") for n in range(101, 107)]
        form = [_hit(f"Điều {n}") for n in range(201, 207)]

        by_query = {"primary query": primary, "validity query": validity, "form query": form}
        with patch(
            "app.hybrid_retrieval._search_single_query",
            side_effect=lambda q, **kw: by_query[q],
        ):
            results = search(
                "primary query",
                top_k=7,
                candidate_k=20,
                mode="keyword",
                query_variants=("validity query", "form query"),
                rerank=False,
            )

        result_ids = {result.chunk_id for result in results}
        self.assertEqual(len(results), 7)
        self.assertIn(primary[0].chunk_id, result_ids)
        self.assertIn(validity[0].chunk_id, result_ids)
        self.assertIn(form[0].chunk_id, result_ids)
        self.assertTrue({hit.chunk_id for hit in primary[:5]} <= result_ids)


if __name__ == "__main__":
    unittest.main()
