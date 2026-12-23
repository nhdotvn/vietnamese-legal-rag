import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from app.scenario_answering import PlannedIssue, retrieve_issue_evidence


@unittest.skipUnless(os.getenv("GROUNDING_ISOLATED"), "requires disposable PostgreSQL")
class EvidenceTest(unittest.TestCase):
    def test_postgres_parent_and_boundary(self):
        from sqlalchemy.orm import Session
        from app.database import engine
        from app.models import LegalChunk, LegalDocument

        self.addCleanup(engine.dispose)
        doc_id, parent_id, child_id = uuid4(), uuid4(), uuid4()
        with Session(engine) as db, db.begin():
            db.add(LegalDocument(id=doc_id, title="Luật mẫu", document_number="1/2026/QH15",
                                 source_filename="test.pdf", source_sha256=uuid4().hex * 2,
                                 ingestion_status="ready"))
            db.flush()
            for index, (key, parent, label, content) in enumerate([
                (parent_id, None, "Điều 1", "Điều 1. Phạm vi\nNội dung"),
                (child_id, parent_id, "Điều 1, Khoản 1", "Nguồn chuẩn"),
            ], 1):
                db.add(LegalChunk(id=key, parent_id=parent, document_id=doc_id, sequence=index,
                                  citation_label=label, page_start=1, page_end=1, content=content))
                db.flush()

        hit = SimpleNamespace(chunk_id=child_id, score=1, text="spoof")
        def load():
            with patch("app.hybrid_retrieval.search", return_value=[hit, hit]):
                return retrieve_issue_evidence(PlannedIssue("Phạm vi?", "phạm vi"))[2]

        context = load()
        item, = context.items
        self.assertEqual(item.text, "Nguồn chuẩn")
        self.assertEqual(item.article_heading, "Điều 1. Phạm vi")
        for delta in (-1, 0, 1):
            with Session(engine) as db, db.begin():
                db.get(LegalChunk, child_id).content = item.text + "x" * (6000 - context.token_upper_bound + delta)
            result = load()
            self.assertEqual(result.max_token_upper_bound, 6000)
            if delta <= 0:
                self.assertEqual(result.token_upper_bound, 6000 + delta)
                self.assertEqual(result.status, "ready")
            else:
                self.assertEqual(result.status, "context_limit_reached")
                self.assertFalse(result.items)
