import os
import unittest
from datetime import date, timedelta
from uuid import uuid4


@unittest.skipUnless(os.getenv("RESPONSE_ISOLATED"), "requires disposable PostgreSQL")
class DemoValidityTest(unittest.TestCase):
    def test_backfill_and_lookup(self):
        from sqlalchemy.orm import Session

        from app.answering import answer_question
        from app.chat_api import _citation_dict
        from app.database import engine
        from app.models import IngestionJob, LegalChunk, LegalDocument
        from scripts.demo_validity import SOURCES, backfill

        self.assertTrue(engine.url.database.startswith("smoke_"))
        self.addCleanup(engine.dispose)
        with Session(engine) as db, db.begin():
            for number, (digest, _, _) in SOURCES.items():
                fields = dict(title="Mẫu", document_number=number, source_filename="test.pdf", source_sha256=digest)
                doc = LegalDocument(**fields)
                db.add(doc)
                db.flush()
                job = IngestionJob(**fields, stored_path="test.pdf", file_size_bytes=1, status="ready",
                                   document_id=doc.id)
                db.add(job)
                for article in (1, 60):
                    parent = uuid4()
                    label = f"Điều {article}"
                    db.add(LegalChunk(id=parent, document_id=doc.id, sequence=article * 2,
                                      citation_label=label, content=f"{label}. Phạm vi"))
                    db.flush()
                    db.add(LegalChunk(document_id=doc.id, parent_id=parent, sequence=article * 2 + 1,
                                      citation_label=f"{label}, Khoản 9", content="Nội dung mẫu."))
            job.document_type = "Sai"
            with self.assertRaises(ValueError):
                backfill(db)
            job.document_type = None
            job.source_sha256 = "0" * 64
            with self.assertRaises(ValueError):
                backfill(db)
            job.source_sha256 = digest
            self.assertEqual(backfill(db), 4)
            self.assertEqual(backfill(db), 0)

        for number, kind, start, note in [
            ("31/2024/QH15", "Luật", date(2024, 8, 1), "61/2022/QH15"),
            ("91/2015/QH13", "Bộ luật", date(2017, 1, 1), "Điều 688"),
        ]:
            for offset in (-1, 0, 1):
                day = start + timedelta(days=offset)
                with self.subTest(number=number, day=day):
                    result = answer_question(f"Trích nguyên văn Điều 1 của {number} ngày {day}")
                    if offset < 0:
                        self.assertEqual(result.status, "insufficient_evidence")
                        self.assertFalse(result.citations)
                        continue
                    self.assertEqual(result.status, "answered")
                    citation, = result.citations
                    data = _citation_dict(citation)
                    self.assertEqual(data["document_number"], number)
                    meta = data["validity"]
                    self.assertEqual(meta["document_type"], kind)
                    self.assertEqual(meta["effective_from"], str(start))
                    self.assertEqual(meta["applied_on"], str(day))
                    self.assertIsNone(meta["effective_to"])
                    self.assertFalse(meta["uncertain"])
                    self.assertIn(note, meta["scope_note"])
        result = answer_question("Trích nguyên văn Điều 60 của 31/2024/QH15 ngày 2024-08-01")
        citation, = result.citations
        self.assertTrue(citation.validity["uncertain"])
