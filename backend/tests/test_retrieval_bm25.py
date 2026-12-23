import os
import unicodedata
import unittest
from contextlib import closing
from unittest.mock import patch

from app.bm25 import BM25_SCHEMA, bm25_document, vietnamese_terms


class BM25Test(unittest.TestCase):
    def test_normalization(self):
        query = "Chuyển nhượng quyền sử dụng đất 31/2024/QH15"
        terms = vietnamese_terms(query)
        self.assertIn("chuyển_nhượng", terms)
        self.assertIn("sử_dụng", terms)
        self.assertIn("31/2024/qh15", terms)
        self.assertEqual(bm25_document(query), bm25_document(unicodedata.normalize("NFD", query.upper())))
        with self.assertRaises(ValueError):
            bm25_document(" ... ")

    @unittest.skipUnless(os.getenv("RETRIEVAL_ISOLATED"), "requires disposable services")
    def test_reindex_changes_only_sparse_then_skips(self):
        from app.database import engine
        from app.models import LegalChunk, LegalDocument
        from app.ingestion.indexing import index_chunks
        from app.hybrid_retrieval import keyword_retrieve
        from app.vector_store import QDRANT_COLLECTION, get_qdrant_client
        from scripts.index_bm25 import main
        from sqlalchemy.orm import Session
        from uuid import uuid4

        self.addCleanup(engine.dispose)
        with Session(engine) as db, db.begin():
            doc = LegalDocument(
                id=uuid4(),
                title="Luật mẫu",
                document_number="31/2024/QH15",
                source_filename="test.pdf",
                source_sha256=uuid4().hex * 2,
                ingestion_status="ready",
            )
            db.add(doc)
            db.flush()
            parent = LegalChunk(
                id=uuid4(), document_id=doc.id, sequence=1, citation_label="Điều 1", content="Điều 1. Đất đai"
            )
            db.add(parent)
            db.flush()
            child_id = uuid4()
            db.add(
                LegalChunk(
                    id=child_id,
                    document_id=doc.id,
                    parent_id=parent.id,
                    sequence=2,
                    citation_label="Điều 1, Khoản 1",
                    content="Chuyển nhượng quyền sử dụng đất.",
                )
            )
        with closing(get_qdrant_client()) as client:

            def read():
                return client.retrieve(QDRANT_COLLECTION, ids=[str(child_id)], with_vectors=True, with_payload=True)[0]

            try:
                with patch("app.ingestion.indexing.embed_texts", return_value=[[1.0] + [0.0] * 1535]):
                    index_chunks()
                before = read()
                client.set_payload(QDRANT_COLLECTION, {"bm25_schema": "legacy"}, points=[str(child_id)], wait=True)
                self.assertFalse(keyword_retrieve("chuyển nhượng"))
                main()
                updated = read()
                self.assertEqual(updated.payload["bm25_schema"], BM25_SCHEMA)
                self.assertEqual(before.vector, updated.vector)
                self.assertEqual(keyword_retrieve("CHUYỂN NHƯỢNG")[0].chunk_id, child_id)
                with patch("scripts.index_bm25.bm25_document", side_effect=AssertionError):
                    main()
                self.assertEqual(read(), updated)
            finally:
                client.delete_collection(QDRANT_COLLECTION)
