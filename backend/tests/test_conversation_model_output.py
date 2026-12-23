"""Regressions for development cases rejected as invalid model output."""
import unittest
from dataclasses import replace
from uuid import uuid4

from app import answering, scenario_answering as rag
from test_scenario_answering import _completion, _context


def _items(*specs):
    base = _context(uuid4(), "x").items[0]
    return replace(_context(uuid4(), "x"), items=tuple(
        replace(base, chunk_id=uuid4(), document_id=uuid4(), document_title=title, document_number=number,
                article_label=article, child_label=clause, text=text)
        for title, number, article, clause, text in specs))


def _answered(context, answer, *cited):
    return answering._validate_completion(_completion(dict(
        status="answered", answer=answer,
        citations=[dict(chunk_id=str(context.items[i].chunk_id)) for i in cited])), context, "model")


CIVIL = ("Bộ luật Dân sự 2015", "91/2015/QH13")
LAND = ("Luật Đất đai 2024", "31/2024/QH15")


class ModelOutputTest(unittest.TestCase):
    def test_empty_query_is_allowed_only_when_asking_back(self):
        issue = dict(question="Cần gì?", search_query="", clarification_codes=["missing_fact"])
        planned = rag._parse_issue_plan(_completion(dict(issues=[issue])))
        self.assertEqual(planned[0].clarification_codes, ("missing_fact",))
        with self.assertRaises(rag._InvalidIssuePlan):
            rag._parse_issue_plan(_completion(dict(issues=[dict(issue, clarification_codes=[])])))

    def test_cross_reference_quoted_from_cited_source(self):
        context = _items((*CIVIL, "Điều 6", "Khoản 2",
                          "Không thể áp dụng tương tự theo khoản 1 Điều này thì áp dụng Điều 3."))
        result = _answered(context, "Theo khoản 2 Điều 6, áp dụng nguyên tắc tại Điều 3.", 0)
        self.assertEqual(result.status, "answered")
        self.assertEqual([c.article_label for c in result.citations], ["Điều 6"])

    def test_reference_absent_from_cited_source_is_rejected(self):
        context = _items((*CIVIL, "Điều 6", "Khoản 2", "Áp dụng Điều 3."))
        for answer in ("Theo Điều 99 thì được.", "Theo khoản 2 Điều 6 và Điều 30 thì được."):
            self.assertEqual(_answered(context, answer, 0).status, "invalid_model_output", answer)

    def test_different_articles_from_two_laws(self):
        context = _items((*LAND, "Điều 29", "Khoản 1", "Quyền thoát nước."),
                         (*CIVIL, "Điều 252", None, "Thoát nước qua bất động sản."))
        result = _answered(context, "Có theo khoản 1 Điều 29 Luật Đất đai 2024 và Điều 252.", 0, 1)
        self.assertEqual(result.status, "answered")
        self.assertEqual({c.article_label for c in result.citations}, {"Điều 29", "Điều 252"})

    def test_same_article_in_two_laws_needs_one_named(self):
        context = _items((*LAND, "Điều 29", None, "a"), (*CIVIL, "Điều 29", None, "b"))
        self.assertEqual(_answered(context, "Theo Điều 29.", 0).status, "invalid_model_output")
        result = _answered(context, "Theo Điều 29 Bộ luật Dân sự 2015.", 1)
        self.assertEqual([c.document_number for c in result.citations], [CIVIL[1]])
