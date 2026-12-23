import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from app.scenario_answering import PlannedIssue, _issue_search_query_variants


class LookupTest(unittest.TestCase):
    def test_no_scenario_specific_query_expansion(self):
        for text in ("14 tuổi mua đồ ăn trưa", "hiệu lực giao dịch qua email", "nhà ở"):
            self.assertEqual(_issue_search_query_variants(PlannedIssue(text, text)), ())
            issue = PlannedIssue(text, text, (text, "thủ tục", "THỦ TỤC"))
            self.assertEqual(_issue_search_query_variants(issue), ("thủ tục",))

    @unittest.skipUnless(os.getenv("RETRIEVAL_ISOLATED"), "requires disposable PostgreSQL")
    def test_explicit_scope_missing_and_unknown_number(self):
        from sqlalchemy.orm import Session
        from app.database import engine
        from app.models import LegalChunk, LegalDocument
        from app.answering import answer_question

        self.addCleanup(engine.dispose)
        with Session(engine) as db, db.begin():
            for number in ("1/2026/QH15", "11/2026/QH15"):
                doc = LegalDocument(
                    id=uuid4(),
                    title="Luật mẫu",
                    document_number=number,
                    source_filename="test.pdf",
                    source_sha256=uuid4().hex * 2,
                    ingestion_status="ready",
                )
                db.add(doc)
                db.flush()
                parent = LegalChunk(
                    id=uuid4(),
                    document_id=doc.id,
                    citation_label="Điều 9",
                    sequence=1,
                    page_start=1,
                    page_end=1,
                    content="Điều 9. Kiểm thử",
                )
                db.add(parent)
                db.flush()
                db.add(
                    LegalChunk(
                        id=uuid4(),
                        document_id=doc.id,
                        parent_id=parent.id,
                        citation_label="Điều 9, Khoản 1",
                        sequence=2,
                        page_start=1,
                        page_end=1,
                        content=f"1. {number}",
                    )
                )
        with patch("app.hybrid_retrieval.search") as search, patch("app.answering._request_completion") as generate:
            result = answer_question("Trích nguyên văn Điều 9 của Luật số 11/2026/QH15.")
            self.assertEqual(result.status, "answered")
            self.assertEqual(result.citations[0].document_number, "11/2026/QH15")
            self.assertIn("1. 11/2026/QH15", result.answer)
            self.assertEqual(answer_question("Trích nguyên văn Điều 9").status, "needs_clarification")
            unknown = answer_question("Trích nguyên văn Điều 9 của 21/2026/QH15", prior_user_questions=("1/2026/QH15",))
            self.assertEqual(unknown.status, "insufficient_evidence")
            search.assert_not_called()
            generate.assert_not_called()
