import os
import unittest
from contextlib import ExitStack, closing
from datetime import date
from unittest.mock import patch
from uuid import uuid4

from app.validity import application_date


class ValidityTest(unittest.TestCase):
    def test_date_resolution(self):
        from app.answering import answer_question
        from app.scenario_answering import answer_situation
        for value in ("01/02/2024", "2024-02-01", "1 tháng 2 năm 2024"):
            self.assertEqual(application_date("ngày " + value), date(2024, 2, 1))
        for value in ("trước đây", "trước ngày 1/1/2023", "năm 2023", "31/02/2024", "1/1/2020 và 2/2/2020"):
            self.assertEqual(answer_question(value).status, "needs_clarification")
            self.assertEqual(answer_situation(value).status, "needs_clarification")
        self.assertIsNotNone(application_date("Điều 1 của 01/2024/QH15"))

    @unittest.skipUnless(os.getenv("VALIDITY_ISOLATED"), "requires isolated database")
    def test_bounds_replacement_and_unknown(self):
        from sqlalchemy.orm import Session
        from app.database import engine
        from app.models import LegalChunk, LegalDocument
        from app.evidence import build_evidence_context
        from app.hybrid_retrieval import search
        from app.ingestion.indexing import index_chunks
        from app.vector_store import QDRANT_COLLECTION, get_qdrant_client

        self.addCleanup(engine.dispose)
        with Session(engine) as db, db.begin():
            for number, start, end, replaces, amends in [
                ("01/TEST", date(2020, 1, 1), None, [], []),
                ("02/TEST", date(2022, 1, 1), date(2023, 1, 1), ["01/TEST"], []),
                ("03/TEST", None, None, [], []),
                ("04/TEST", date(2021, 1, 1), None, [], ["01/TEST"]),
            ]:
                doc = LegalDocument(id=uuid4(), title="Luật mẫu", document_number=number,
                                    source_filename="fixture.pdf", source_sha256=uuid4().hex * 2,
                                    effective_from=start, effective_to=end, replaces=replaces, amends=amends)
                db.add(doc)
                db.flush()
                parent = uuid4()
                for seq, key, ref in [(1, parent, None), (2, uuid4(), parent)]:
                    db.add(LegalChunk(id=key, document_id=doc.id, parent_id=ref, sequence=seq,
                                      citation_label="Điều 1" if not ref else "Điều 1, Khoản 1",
                                      content="Điều 1. Phạm vi" if not ref else "Phạm vi áp dụng."))
                    db.flush()

        def lookup(number, day):
            return build_evidence_context(f"Điều 1 của {number}/TEST ngày {day}", ())

        for number, day, ok in [
            ("01", "31/12/2019", False), ("01", "01/01/2020", True), ("01", "31/12/2021", True),
            ("01", "01/01/2022", False), ("02", "01/01/2022", True), ("02", "01/01/2023", True),
            ("02", "02/01/2023", False), ("01", "02/01/2023", False),
        ]:
            self.assertEqual(bool(lookup(number, day).items), ok, (number, day))
        self.assertIn("sửa đổi", lookup("01", "31/12/2021").scope_note)
        self.assertIn("Thiếu dữ liệu", lookup("03", "01/01/2023").scope_note)

        with closing(get_qdrant_client()) as client:
            try:
                def vectors(texts):
                    return [[1.0] + [0.0] * 1535 for _ in texts]
                with patch("app.ingestion.indexing.embed_texts", vectors), patch("app.retrieval.embed_texts", vectors):
                    index_chunks()
                    for mode in ("vector", "keyword", "hybrid"):
                        hits = search("Phạm vi", mode=mode, applied_on=date(2022, 1, 1), rerank=False)
                        self.assertEqual({h.document_number for h in hits}, {"02/TEST", "03/TEST", "04/TEST"})
                        # Reference path uses a separate connection for each branch.
                        with ExitStack() as stack:
                            dense = stack.enter_context(closing(get_qdrant_client()))
                            sparse = stack.enter_context(closing(get_qdrant_client()))
                            stack.enter_context(patch("app.retrieval.search_client", return_value=dense))
                            stack.enter_context(patch("app.hybrid_retrieval.search_client", return_value=sparse))
                            reference = search("Phạm vi", mode=mode, applied_on=date(2022, 1, 1), rerank=False)
                        self.assertGreater(len(reference), 1)
                        self.assertEqual(hits, reference, mode)  # ordered IDs, scores and both ranks
                        ctx = build_evidence_context("Phạm vi ngày 01/01/2020", hits)
                        self.assertEqual({i.document_number for i in ctx.items}, {"03/TEST"})
                    self._compare_batched_queries(client, hits)
            finally:
                client.delete_collection(QDRANT_COLLECTION)

    def _compare_batched_queries(self, client, hits):
        from qdrant_client.models import PointVectors
        from app.hybrid_retrieval import search
        from app.retrieval_trace import capture_retrieval_trace
        from app.validity import turn_filters
        from app.vector_store import QDRANT_COLLECTION

        # A different best match for every input makes swapped vectors observable.
        queries = ["Phạm vi", "áp dụng", "quy định"]
        vectors = {q: [float(i == j) for j in range(1536)] for i, q in enumerate(queries)}
        client.update_vectors(QDRANT_COLLECTION, points=[
            PointVectors(id=str(hit.chunk_id), vector={"": vectors[q]})
            for hit, q in zip(hits, queries, strict=True)
        ], wait=True)
        for mode in ("vector", "hybrid"):
            options = dict(applied_on=date(2022, 1, 1), mode=mode, rerank=False)
            with patch("app.retrieval.embed_texts", side_effect=lambda texts: [vectors[q] for q in texts]) as embed:
                reference = [search(q, **options) for q in queries]
                self.assertEqual(embed.call_count, 3)
                embed.reset_mock()
                with capture_retrieval_trace() as trace, turn_filters():
                    search(queries[0], query_variants=queries[1:], **options)
                embed.assert_called_once_with(queries)
            if mode == "vector":
                self.assertEqual([rows[0].chunk_id for rows in reference], [h.chunk_id for h in hits])
            rankings = [e["candidates"] for e in trace if e["stage"] == "query"]
            for before, after in zip(reference, rankings, strict=True):
                self.assertEqual([(h.chunk_id, h.score) for h in before],
                                 [(h["chunk_id"], h["score"]) for h in after])
