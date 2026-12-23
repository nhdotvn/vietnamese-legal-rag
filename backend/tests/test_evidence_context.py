import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from app.evidence import (
    _article_number,
    _load_sibling_children,
    _query_document_scope,
    _requested_article_numbers,
    _requests_last_article,
    _token_upper_bound,
    _Document,
)


class EvidenceContextHelpersTest(unittest.TestCase):
    def test_requested_article_numbers_are_normalized_and_deduplicated(self):
        question = "Theo Điều 20, xem thêm dieu 21 và Điều 20 lần nữa."

        self.assertEqual(_requested_article_numbers(question), (20, 21))

    def test_last_article_phrases_are_recognized(self):
        self.assertTrue(_requests_last_article("Điều cuối cùng là gì?"))
        self.assertTrue(_requests_last_article("Điều cuối của luật dân sự"))
        self.assertTrue(_requests_last_article("Điều sau cùng là gì?"))
        self.assertFalse(_requests_last_article("Điều 5 là gì?"))

    def test_article_parser_does_not_confuse_neighboring_numbers(self):
        self.assertEqual(_article_number("Điều 5"), 5)
        self.assertEqual(_article_number("Điều 50, Khoản 1"), 50)
        self.assertIsNone(_article_number("Khoản 5 Điều 50"))

    def test_document_scope_matches_title_without_year_or_diacritics(self):
        civil = _Document(
            id=uuid4(),
            title="Bộ luật Dân sự 2015",
            document_number="91/2015/QH13",
            source_filename="civil.pdf",
        )
        land = _Document(
            id=uuid4(),
            title="Luật Đất đai 2024",
            document_number="31/2024/QH15",
            source_filename="land.pdf",
        )

        scope, named = _query_document_scope(
            "Theo bo luat dan su, Điều 463 quy định gì?",
            [civil, land],
        )

        self.assertEqual(scope, {civil.id})
        self.assertTrue(named)

    def test_document_scope_matches_common_civil_code_short_name(self):
        civil = _Document(
            id=uuid4(),
            title="Bộ luật Dân sự 2015",
            document_number="91/2015/QH13",
            source_filename="civil.pdf",
        )

        scope, named = _query_document_scope(
            "Điều 1 của luật dân sự là gì?",
            [civil],
        )

        self.assertEqual(scope, {civil.id})
        self.assertTrue(named)

    def test_article_follow_up_inherits_scope_from_prior_user_question(self):
        civil = _Document(
            id=uuid4(),
            title="Bộ luật Dân sự 2015",
            document_number="91/2015/QH13",
            source_filename="civil.pdf",
        )
        land = _Document(
            id=uuid4(),
            title="Luật Đất đai 2024",
            document_number="31/2024/QH15",
            source_filename="land.pdf",
        )

        scope, named = _query_document_scope(
            "Điều 5 là gì?",
            [civil, land],
            prior_user_questions=("Điều 1 của luật dân sự là gì?",),
        )

        self.assertEqual(scope, {civil.id})
        self.assertTrue(named)

    def test_explicit_unknown_law_does_not_inherit_previous_law(self):
        civil = _Document(
            id=uuid4(),
            title="Bộ luật Dân sự 2015",
            document_number="91/2015/QH13",
            source_filename="civil.pdf",
        )

        scope, named = _query_document_scope(
            "Điều 5 Bộ luật Lao động là gì?",
            [civil],
            prior_user_questions=("Điều 1 của luật dân sự là gì?",),
        )

        self.assertEqual(scope, set())
        self.assertTrue(named)

    def test_unavailable_law_is_not_mapped_to_a_stored_document(self):
        civil = _Document(
            id=uuid4(),
            title="Bộ luật Dân sự 2015",
            document_number="91/2015/QH13",
            source_filename="civil.pdf",
        )

        scope, named = _query_document_scope(
            "Theo Bộ luật Lao động, Điều 20 quy định gì?",
            [civil],
        )

        self.assertEqual(scope, set())
        self.assertTrue(named)

    def test_utf8_byte_budget_is_conservative_for_multibyte_text(self):
        text = "Điều 20 quy định."

        self.assertEqual(_token_upper_bound(text), len(text.encode("utf-8")))
        self.assertGreater(_token_upper_bound(text), len(text))


class SiblingArticleContextTest(unittest.TestCase):
    def test_expansion_is_limited_to_two_best_supported_articles(self):
        parent_ids = [uuid4(), uuid4(), uuid4()]
        retrieved = [
            SimpleNamespace(
                id=uuid4(),
                parent_id=parent_ids[0],
                parent=SimpleNamespace(
                    label="Điều 10",
                    content="Quyền đối với tài sản.",
                ),
                content="Tài sản.",
            ),
            SimpleNamespace(
                id=uuid4(),
                parent_id=parent_ids[0],
                parent=SimpleNamespace(
                    label="Điều 10",
                    content="Quyền đối với tài sản.",
                ),
                content="Tài sản.",
            ),
            SimpleNamespace(
                id=uuid4(),
                parent_id=parent_ids[1],
                parent=SimpleNamespace(
                    label="Điều 11",
                    content="Quyền về đời sống riêng tư.",
                ),
                content="Đời sống riêng tư.",
            ),
            SimpleNamespace(
                id=uuid4(),
                parent_id=parent_ids[1],
                parent=SimpleNamespace(
                    label="Điều 11",
                    content="Quyền về đời sống riêng tư.",
                ),
                content="Đời sống riêng tư.",
            ),
            SimpleNamespace(
                id=uuid4(),
                parent_id=parent_ids[2],
                parent=SimpleNamespace(
                    label="Điều 12",
                    content="Bảo vệ bí mật cá nhân.",
                ),
                content="Bí mật cá nhân.",
            ),
            SimpleNamespace(
                id=uuid4(),
                parent_id=parent_ids[2],
                parent=SimpleNamespace(
                    label="Điều 12",
                    content="Bảo vệ bí mật cá nhân.",
                ),
                content="Bí mật cá nhân.",
            ),
        ]
        document_id = uuid4()
        document = SimpleNamespace(
            id=document_id,
            title="Bộ luật Dân sự 2015",
            document_number="91/2015/QH13",
            source_filename="civil.pdf",
            ingestion_status="ready",
        )
        rows = []
        for parent_id in parent_ids[1:]:
            parent = SimpleNamespace(
                id=parent_id,
                document_id=document_id,
                citation_label="Điều 32",
                content="Điều 32. Quyền đối với hình ảnh",
            )
            child = SimpleNamespace(
                id=uuid4(),
                parent_id=parent_id,
                document_id=document_id,
                sequence=3,
                citation_label="Điều 32, Khoản 3",
                content="Người có quyền yêu cầu bồi thường thiệt hại.",
                page_start=10,
                page_end=10,
            )
            rows.append((child, parent, document))

        query = MagicMock()
        query.join.return_value = query
        query.where.return_value = query
        query.order_by.return_value = query
        session = MagicMock()
        session.execute.return_value.all.return_value = rows
        parent_field = MagicMock()
        parent_field.in_.return_value = "parent-filter"
        chunk_model = SimpleNamespace(
            parent_id=parent_field,
            id=MagicMock(),
            document_id=MagicMock(),
            sequence=MagicMock(),
        )
        parent_model = SimpleNamespace(
            id=MagicMock(),
            parent_id=MagicMock(),
            document_id=MagicMock(),
            sequence=MagicMock(),
        )
        document_model = SimpleNamespace(
            id=MagicMock(),
            ingestion_status=MagicMock(),
        )

        with (
            patch("app.evidence.aliased", return_value=parent_model),
            patch("app.evidence.select", return_value=query),
        ):
            expanded = _load_sibling_children(
                session,
                retrieved,
                chunk_model,
                document_model,
                question="đời sống riêng tư bí mật cá nhân",
                max_articles=2,
            )

        self.assertEqual(len(expanded), 2)
        self.assertEqual(
            parent_field.in_.call_args.args[0],
            parent_ids[1:],
        )
        self.assertEqual(
            [child.parent_id for child in expanded],
            parent_ids[1:],
        )


if __name__ == "__main__":
    unittest.main()
