import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from app.answering import _blocked_answer
from app.evidence import ArticleResolution, _as_evidence_item, _Child, _Document, _Parent, _render, build_evidence_context


def child(parent, sequence, text):
    return _Child(uuid4(), parent.id, parent.document_id, sequence, f"{parent.label}, Khoản {sequence}",
                  text, 1, 1, _Document(parent.document_id, "Luật mẫu", "1/2026/QH15", "mau.pdf"), parent)


class BudgetTest(unittest.TestCase):
    def setUp(self):
        document = uuid4()
        self.parents = [_Parent(uuid4(), document, f"Điều {n}", f"Điều {n}. Tiêu đề") for n in range(1, 6)]
        self.hits = [child(parent, 1, f"Nguồn truy xuất {n}.") for n, parent in enumerate(self.parents, 1)]
        self.sibling = child(self.parents[0], 2, "Khoản liền kề rất dài. " * 100)

    def build(self, fits, *, hits=None, siblings=(), article=(), question="Điều kiện giao dịch?"):
        hits = self.hits if hits is None else hits
        metadata = {c.id: (1.0 / i, "rrf", i) for i, c in enumerate(hits, 1)}
        budget = len(_render([_as_evidence_item(c, metadata) for c in fits]).encode("utf-8"))
        resolutions = (ArticleResolution(1, "found", ("Luật mẫu",)),) if article else ()
        with (
            patch("app.evidence._database_dependencies", return_value=(object(), object(), object())),
            patch("app.evidence.eligible_documents", return_value={self.parents[0].document_id: None}),
            patch("app.evidence.Session", return_value=MagicMock()),
            patch("app.evidence._load_retrieval_children", return_value=(hits, metadata)),
            patch("app.evidence._load_sibling_children", return_value=list(siblings)),
            patch("app.evidence._load_article_context", return_value=(list(article), resolutions)),
        ):
            return build_evidence_context(question, (), max_token_upper_bound=budget,
                                          expand_retrieved_article_siblings=True)

    def test_sibling_clause_never_displaces_a_retrieved_hit(self):
        context = self.build(self.hits, siblings=[self.sibling])
        self.assertEqual([i.chunk_id for i in context.items], [c.id for c in self.hits])
        self.assertEqual(context.omitted_chunk_ids, (self.sibling.id,))
        self.assertEqual(context.status, "ready")
        self.assertIn("lược bớt", context.scope_note)
        self.assertIsNone(_blocked_answer(context))

    def test_low_ranked_hit_left_out_does_not_block(self):
        context = self.build(self.hits[:3])
        self.assertEqual(context.omitted_chunk_ids, tuple(c.id for c in self.hits[3:]))
        self.assertEqual(context.status, "ready")
        self.assertIsNone(_blocked_answer(context))

    def test_top_ranked_hit_left_out_still_blocks(self):
        context = self.build(self.hits[:2])
        self.assertEqual(context.status, "partial_context_limit")
        self.assertEqual(_blocked_answer(context).status, "insufficient_evidence")

    def test_requested_article_that_does_not_fit_still_blocks(self):
        article = [replace(self.hits[0]), self.sibling]
        context = self.build(article[:1], article=article, question="Điều 1 quy định gì?")
        self.assertEqual(context.status, "partial_context_limit")
        self.assertIsNotNone(_blocked_answer(context))
