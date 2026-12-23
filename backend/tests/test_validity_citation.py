import json
import os
import unittest
from datetime import date
from pathlib import Path
from uuid import uuid4

from app.answering import _validate_completion, answer_question
from app.chat_api import _citation_dict, _public_citation_payload
from test_scenario_answering import _completion


@unittest.skipUnless(os.getenv("VALIDITY_ISOLATED"), "requires disposable PostgreSQL")
class CitationEval(unittest.TestCase):
    def test_date_cases(self):
        from sqlalchemy.orm import Session
        from app.database import engine
        from app.models import LegalChunk, LegalDocument

        self.addCleanup(engine.dispose)
        with Session(engine) as db, db.begin():
            for number, start, end, amends in [
                ("01/TEST", date(2024, 1, 1), date(2024, 12, 31), []),
                ("02/TEST", date(2024, 6, 1), None, ["01/TEST"]),
                ("03/TEST", None, None, []),
            ]:
                doc = LegalDocument(title="Luật mẫu", document_number=number, document_type="Luật",
                                    effective_from=start, effective_to=end, amends=amends,
                                    source_filename="fixture.pdf", source_sha256=uuid4().hex * 2)
                db.add(doc)
                db.flush()
                parent = uuid4()
                for seq, key, ref in [(1, parent, None), (2, uuid4(), parent)]:
                    db.add(LegalChunk(id=key, document_id=doc.id, parent_id=ref, sequence=seq,
                                      citation_label="Điều 1" if not ref else "Điều 1, Khoản 1",
                                      content="Điều 1. Phạm vi" if not ref else "Nội dung mẫu."))
                    db.flush()
        cases = json.loads((Path(__file__).parents[2] / "evaluation/validity_v1.json").read_text())
        self.assertEqual({c["id"] for c in cases}, {"before", "start", "amendment", "last", "expired", "unknown"})
        for case in cases:
            with self.subTest(case=case["id"]):
                result = answer_question(f"Trích nguyên văn Điều 1 của {case['number']} ngày {case['date']}")
                self.assertEqual(result.status, case["status"])
                if result.status != "answered":
                    self.assertFalse(result.citations)
                    continue
                citation, = result.citations
                payload = _citation_dict(citation)
                self.assertNotIn("quote", payload)
                self.assertEqual(_public_citation_payload(json.loads(json.dumps(payload))), payload)
                snapshot = payload["validity"]
                self.assertEqual(payload["document_number"], case["number"])
                self.assertEqual(snapshot["applied_on"], case["date"])
                self.assertEqual(snapshot["uncertain"], case["uncertain"])
                self.assertEqual(snapshot["amended_by"], case.get("amended_by", []))
                self.assertEqual(snapshot["effective_from"], None if case["uncertain"] else "2024-01-01")
                self.assertEqual(snapshot["effective_to"], None if case["uncertain"] else "2024-12-31")
                generated = _completion(dict(status="answered", answer="Nội dung mẫu.",
                                             citations=[dict(chunk_id=str(citation.chunk_id))]))
                checked = _validate_completion(generated, result.evidence_context, "fixture")
                self.assertEqual(_citation_dict(checked.citations[0]), payload)
