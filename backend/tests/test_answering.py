import json
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

from app.answering import (
    SCENARIO_SYSTEM_PROMPT,
    _blocked_answer,
    _request_completion,
    _request_support_verification,
    _validate_support_completion,
    _validate_completion,
    _verbatim_article_answer,
    answer_from_context,
    answer_question,
)
from app.evidence import (
    ArticleResolution,
    EvidenceContext,
    EvidenceItem,
    _render,
)


class AnsweringTest(unittest.TestCase):
    def setUp(self):
        self.chunk_id = uuid4()
        self.text = "Người thành niên là người từ đủ mười tám tuổi trở lên."
        item = EvidenceItem(
            chunk_id=self.chunk_id,
            parent_id=uuid4(),
            document_id=uuid4(),
            document_title="Bộ luật Dân sự 2015",
            document_number="91/2015/QH13",
            source_filename="civil.pdf",
            article_label="Điều 20",
            article_heading="Điều 20. Người thành niên",
            child_label="Điều 20, Khoản 1",
            page_start=10,
            page_end=10,
            text=self.text,
            score=0.8,
            score_kind="rrf",
            retrieval_rank=1,
            origin="retrieval",
        )
        self.context = EvidenceContext(
            items=(item,),
            rendered_text=self.text,
            token_upper_bound=100,
            max_token_upper_bound=12_000,
            requested_articles=(),
            omitted_chunk_ids=(),
            status="ready",
        )

    def _completion(self, payload, *, usage=None):
        message = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
        choice = SimpleNamespace(finish_reason="stop", message=message)
        return SimpleNamespace(
            choices=[choice],
            model="openai/gpt-6-luna",
            usage=usage,
        )

    def _support_completion(self, supported, *, usage=None):
        return self._completion(
            {
                "supported": supported,
                "unsupported_claims": [] if supported else ["Kết luận vượt quá nội dung nguồn."],
            },
            usage=usage,
        )

    def _article_context(self):
        return replace(
            self.context,
            requested_articles=(ArticleResolution(20, "found"),),
        )

    def test_verbatim_article_returns_all_db_chunks_and_citations_without_provider(self):
        first = replace(self.context.items[0], text="1. Nội dung khoản một.")
        second = replace(
            first, chunk_id=uuid4(), child_label="Điều 20, Khoản 2",
            text="2. Nội dung khoản hai.", page_start=11, page_end=11,
        )
        context = replace(self._article_context(), items=(first, second))
        with (
            patch("app.answering._request_completion") as generate,
            patch("app.answering._request_support_verification") as verify,
        ):
            result = answer_from_context(
                'Trích nguyên văn Điều 20 trong tài liệu “Bộ luật Dân sự 2015” và dẫn nguồn.',
                context,
            )
        generate.assert_not_called()
        verify.assert_not_called()
        self.assertEqual(result.status, "answered")
        self.assertEqual(
            result.answer,
            first.article_heading + "\n" + first.text + "\n" + second.text,
        )
        self.assertEqual([c.quote for c in result.citations], [first.text, second.text])
        self.assertEqual(result.citations[1].page_start, 11)
        self.assertIsNone(result.model)

    def test_verbatim_article_does_not_duplicate_heading_and_keeps_scope_note(self):
        first = self.context.items[0]
        text = first.article_heading + "\n" + first.text
        context = replace(
            self._article_context(), items=(replace(first, text=text),),
            scope_note="Chỉ phản ánh tài liệu đã nạp.",
        )
        result = _verbatim_article_answer("Trích nguyên văn Điều 20", context)
        self.assertEqual(result.answer, text + "\n\n" + context.scope_note)

    def test_verbatim_article_accepts_document_number_and_upload_title(self):
        for title, identity in (
            ("Luật Đất Đai - 1", "Luật Đất Đai - 1"),
            ("Bộ luật Dân sự 2015", "91/2015/QH13"),
        ):
            with self.subTest(identity=identity):
                item = replace(self.context.items[0], document_title=title)
                context = replace(self._article_context(), items=(item,))
                result = _verbatim_article_answer(
                    f"Trích nguyên văn Điều 20 trong tài liệu {identity} và dẫn nguồn.",
                    context,
                )
                self.assertIsNotNone(result)

    def test_verbatim_article_rejects_partial_ambiguous_and_mixed_evidence(self):
        context = self._article_context()
        for invalid in (
            replace(context, status="partial_context_limit"),
            replace(context, omitted_chunk_ids=(uuid4(),)),
            replace(context, requested_articles=(ArticleResolution(20, "ambiguous"),)),
            replace(context, requested_articles=()),
            replace(context, items=()),
            replace(context, items=(context.items[0], replace(context.items[0], document_id=uuid4()))),
            replace(context, items=(replace(context.items[0], text=""),)),
            replace(context, items=(replace(context.items[0], article_label="Điều 21"),)),
        ):
            with self.subTest(context=invalid):
                self.assertIsNone(_verbatim_article_answer("Trích nguyên văn Điều 20", invalid))

    def test_verbatim_route_rejects_analysis_other_documents_and_partial_article_requests(self):
        for question in (
            "Trích nguyên văn Điều 20 và giải thích điều kiện áp dụng",
            "Trích nguyên văn Điều 20 trong Luật Đất đai",
            "Trích nguyên văn Khoản 1 Điều 20",
            "Trích nguyên văn Điều 20 và Điều 21",
            "Trích nguyên văn Điều 21",
            "Trích nguyên văn Điều 20 nhưng bỏ ngoại lệ",
        ):
            with self.subTest(question=question):
                self.assertIsNone(_verbatim_article_answer(question, self._article_context()))

    def test_missing_verbatim_article_stays_blocked_without_provider(self):
        context = replace(
            self._article_context(), status="article_not_found", items=(),
            requested_articles=(ArticleResolution(20, "not_found"),),
        )
        with patch("app.answering._request_completion") as generate:
            result = answer_from_context("Trích nguyên văn Điều 20", context)
        generate.assert_not_called()
        self.assertEqual(result.status, "insufficient_evidence")

    def test_exact_article_question_skips_vector_retrieval(self):
        question = "Điều 1 của luật dân sự là gì?"
        result = object()

        with (
            patch("app.hybrid_retrieval.search") as search,
            patch(
                "app.answering.build_evidence_context",
                return_value=self.context,
            ) as build_context,
            patch(
                "app.answering.answer_from_context",
                return_value=result,
            ),
        ):
            actual = answer_question(question)

        self.assertIs(actual, result)
        search.assert_not_called()
        build_context.assert_called_once_with(
            question,
            (),
            prior_user_questions=(),
        )

    def test_last_article_question_skips_vector_retrieval(self):
        question = "Điều cuối cùng là gì?"
        result = object()

        with (
            patch("app.hybrid_retrieval.search") as search,
            patch(
                "app.answering.build_evidence_context",
                return_value=self.context,
            ) as build_context,
            patch(
                "app.answering.answer_from_context",
                return_value=result,
            ),
        ):
            actual = answer_question(question)

        self.assertIs(actual, result)
        search.assert_not_called()
        build_context.assert_called_once_with(
            question,
            (),
            prior_user_questions=(),
        )

    def test_ambiguous_last_article_asks_a_friendly_follow_up(self):
        context = EvidenceContext(
            items=(),
            rendered_text="",
            token_upper_bound=0,
            max_token_upper_bound=12_000,
            requested_articles=(
                ArticleResolution(
                    None,
                    "ambiguous",
                    ("Bộ luật Dân sự 2015", "Luật Đất đai 2024"),
                    requested_kind="last",
                ),
            ),
            omitted_chunk_ids=(),
            status="article_ambiguous",
        )

        result = _blocked_answer(context)

        self.assertEqual(result.status, "needs_clarification")
        self.assertIn("Mình thấy có nhiều văn bản", result.answer)
        self.assertIn("Bạn muốn hỏi văn bản nào?", result.answer)

    def test_last_article_answer_includes_loaded_corpus_limit(self):
        scope_note = (
            "Trong tài liệu hiện có về Bộ luật Dân sự 2015, Điều 364 là "
            "điều có số lớn nhất mình tìm thấy."
        )
        item = replace(
            self.context.items[0],
            article_label="Điều 364",
            article_heading="Điều 364. Quy định cuối trong tài liệu đã nạp",
            child_label="Điều 364, Khoản 1",
        )
        context = replace(self.context, items=(item,), scope_note=scope_note)
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Điều 364 quy định nội dung này.",
                "citations": [
                    {"chunk_id": str(self.chunk_id), "quote": self.text}
                ],
            }
        )

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-6-luna",
                    "OPENROUTER_API_KEY": "test-key",
                    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ),
            patch("app.answering._request_completion", return_value=completion),
            patch(
                "app.answering._request_support_verification",
                return_value=self._support_completion(True),
            ),
        ):
            result = answer_from_context("Điều cuối cùng là gì?", context)

        self.assertEqual(result.status, "answered")
        self.assertTrue(result.answer.endswith(scope_note))

    def test_valid_verbatim_citation_is_mapped_to_source_metadata(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Người thành niên từ đủ mười tám tuổi trở lên.",
                "citations": [
                    {
                        "chunk_id": str(self.chunk_id),
                        "quote": (
                            "Người thành niên là người từ đủ mười tám tuổi "
                            "trở lên."
                        ),
                    }
                ],
            },
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=35),
        )

        result = _validate_completion(completion, self.context, "configured-model")

        self.assertEqual(result.status, "answered")
        self.assertEqual(result.citations[0].chunk_id, self.chunk_id)
        self.assertEqual(result.citations[0].article_label, "Điều 20")
        self.assertEqual(result.prompt_tokens, 120)

    def test_unknown_source_id_is_rejected(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Có căn cứ.",
                "citations": [
                    {"chunk_id": str(uuid4()), "quote": self.text}
                ],
            }
        )

        result = _validate_completion(completion, self.context, "model")

        self.assertEqual(result.status, "invalid_model_output")
        self.assertEqual(result.error_code, "unknown_citation_id")

    def test_unknown_source_id_maps_only_from_explicit_reference_in_evidence(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": (
                    "Theo Khoản 1 Điều 20 Bộ luật Dân sự, người thành niên "
                    "là người từ đủ mười tám tuổi trở lên."
                ),
                "citations": [{"chunk_id": str(uuid4())}],
            }
        )

        result = _validate_completion(completion, self.context, "model")

        self.assertEqual(result.status, "answered")
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0].chunk_id, self.chunk_id)
        self.assertEqual(result.citations[0].quote, self.text)

    def test_explicit_article_clause_reference_canonicalizes_mismatched_citation(self):
        clause_two = replace(
            self.context.items[0],
            chunk_id=uuid4(),
            child_label="Điều 20, Khoản 2",
            text="Người thành niên có năng lực hành vi dân sự đầy đủ.",
        )
        context = replace(self.context, items=(self.context.items[0], clause_two))
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Theo Khoản 1 Điều 20 Bộ luật Dân sự, người thành niên là người từ đủ 18 tuổi.",
                "citations": [{"chunk_id": str(clause_two.chunk_id)}],
            }
        )

        result = _validate_completion(completion, context, "model")

        self.assertEqual(result.status, "answered")
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0].chunk_id, self.chunk_id)
        self.assertEqual(result.citations[0].child_label, "Điều 20, Khoản 1")

    def test_shorthand_clause_references_follow_the_last_named_article(self):
        clause_two = replace(
            self.context.items[0],
            chunk_id=uuid4(),
            child_label="Điều 20, Khoản 2",
            text="Giao dịch do người đại diện thực hiện.",
        )
        clause_three = replace(
            self.context.items[0],
            chunk_id=uuid4(),
            child_label="Điều 20, Khoản 3",
            text="Có trường hợp ngoại lệ theo luật.",
        )
        context = replace(
            self.context,
            items=(self.context.items[0], clause_two, clause_three),
        )
        completion = self._completion(
            {
                "status": "answered",
                "answer": (
                    "Theo Điều 20 khoản 1, người thành niên đủ 18 tuổi. "
                    "Khoản 2 quy định giao dịch do người đại diện thực hiện; "
                    "khoản 3 có trường hợp ngoại lệ."
                ),
                "citations": [{"chunk_id": str(self.chunk_id)}],
            }
        )

        result = _validate_completion(completion, context, "model")

        self.assertEqual(result.status, "answered")
        self.assertEqual(
            {citation.child_label for citation in result.citations},
            {"Điều 20, Khoản 1", "Điều 20, Khoản 2", "Điều 20, Khoản 3"},
        )

    def test_clause_before_new_article_does_not_inherit_previous_article(self):
        clause_two_article_twenty_five = replace(
            self.context.items[0],
            chunk_id=uuid4(),
            article_label="Điều 25",
            child_label="Điều 25, Khoản 2",
            text="Điều kiện thứ hai được áp dụng.",
        )
        context = replace(
            self.context,
            items=(self.context.items[0], clause_two_article_twenty_five),
        )
        completion = self._completion(
            {
                "status": "answered",
                "answer": (
                    "Điều 20 khoản 1 quy định về người thành niên. "
                    "Khoản 2 Điều 25 quy định điều kiện thứ hai."
                ),
                "citations": [{"chunk_id": str(self.chunk_id)}],
            }
        )

        result = _validate_completion(completion, context, "model")

        self.assertEqual(result.status, "answered")
        self.assertEqual(
            {citation.child_label for citation in result.citations},
            {"Điều 20, Khoản 1", "Điều 25, Khoản 2"},
        )

    def test_unavailable_shorthand_clause_does_not_override_exact_citation(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": (
                    "Theo Điều 20 khoản 1, người thành niên đủ 18 tuổi. "
                    "Khoản 2 có quy định khác."
                ),
                "citations": [{"chunk_id": str(self.chunk_id)}],
            }
        )

        result = _validate_completion(completion, self.context, "model")

        self.assertEqual(result.status, "answered")
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0].child_label, "Điều 20, Khoản 1")

    def test_explicit_clause_reference_still_fails_without_matching_evidence(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Theo Điều 20 khoản 2, giao dịch có hiệu lực.",
                "citations": [{"chunk_id": str(self.chunk_id)}],
            }
        )

        result = _validate_completion(completion, self.context, "model")

        self.assertEqual(result.status, "invalid_model_output")
        self.assertEqual(result.error_code, "citation_reference_unresolved")

    def test_unknown_source_id_is_not_mapped_when_article_is_ambiguous(self):
        civil_item = self.context.items[0]
        land_item = replace(
            civil_item,
            chunk_id=uuid4(),
            parent_id=uuid4(),
            document_id=uuid4(),
            document_title="Luật Đất đai 2024",
            document_number="31/2024/QH15",
        )
        context = replace(self.context, items=(civil_item, land_item))
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Theo Khoản 1 Điều 20, điều kiện được đáp ứng.",
                "citations": [{"chunk_id": str(uuid4())}],
            }
        )

        result = _validate_completion(completion, context, "model")

        self.assertEqual(result.status, "invalid_model_output")
        self.assertEqual(result.error_code, "unknown_citation_id")

    def test_generated_quote_is_replaced_with_exact_database_text(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Có căn cứ.",
                "citations": [
                    {
                        "chunk_id": str(self.chunk_id),
                        "quote": "Người thành niên đủ 18 tuổi.",
                    }
                ],
            }
        )

        result = _validate_completion(completion, self.context, "model")

        self.assertEqual(result.status, "answered")
        self.assertEqual(result.citations[0].quote, self.text)

    def test_chunk_id_only_citation_is_accepted(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Có căn cứ.",
                "citations": [{"chunk_id": str(self.chunk_id)}],
            }
        )

        result = _validate_completion(completion, self.context, "model")

        self.assertEqual(result.status, "answered")
        self.assertEqual(result.citations[0].quote, self.text)

    def test_answered_without_citations_is_rejected(self):
        completion = self._completion(
            {"status": "answered", "answer": "Có căn cứ.", "citations": []}
        )

        result = _validate_completion(completion, self.context, "model")

        self.assertEqual(result.status, "invalid_model_output")
        self.assertEqual(result.error_code, "answered_without_citation")

    def test_optional_citation_is_canonicalized_for_clarification(self):
        completion = self._completion(
            {
                "status": "needs_clarification",
                "answer": "Bạn vui lòng cho biết giao dịch được thực hiện khi nào?",
                "citations": [
                    {
                        "chunk_id": str(self.chunk_id),
                        "quote": "Câu trích dẫn không tồn tại trong nguồn.",
                    }
                ],
            }
        )

        result = _validate_completion(completion, self.context, "model")

        self.assertEqual(result.status, "needs_clarification")
        self.assertEqual(result.citations[0].chunk_id, self.chunk_id)
        self.assertEqual(result.citations[0].quote, self.text)

    def test_missing_article_is_refused_without_calling_provider(self):
        context = EvidenceContext(
            items=(),
            rendered_text="",
            token_upper_bound=0,
            max_token_upper_bound=12_000,
            requested_articles=(ArticleResolution(463, "not_found"),),
            omitted_chunk_ids=(),
            status="article_not_found",
        )

        with patch("app.answering._request_completion") as request:
            result = answer_from_context(
                "Điều 463 Bộ luật Dân sự quy định gì?",
                context,
            )

        request.assert_not_called()
        self.assertEqual(result.status, "insufficient_evidence")

    def test_complete_context_is_sent_to_provider_and_validated(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Người thành niên từ đủ mười tám tuổi trở lên.",
                "citations": [
                    {
                        "chunk_id": str(self.chunk_id),
                        "quote": self.text,
                    }
                ],
            }
        )

        progress_stages = []
        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-6-luna",
                    "OPENROUTER_API_KEY": "test-key",
                    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ),
            patch(
                "app.answering._request_completion",
                return_value=completion,
            ) as request,
            patch(
                "app.answering._request_support_verification",
                return_value=self._support_completion(
                    True,
                    usage=SimpleNamespace(prompt_tokens=15, completion_tokens=5),
                ),
            ) as verify,
        ):
            result = answer_from_context(
                "Theo Điều 20, người thành niên từ độ tuổi nào?",
                self.context,
                on_progress=progress_stages.append,
            )

        request.assert_called_once()
        verify.assert_called_once()
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.citations[0].chunk_id, self.chunk_id)
        self.assertEqual(result.prompt_tokens, 15)
        self.assertEqual(result.completion_tokens, 5)
        self.assertEqual(
            progress_stages,
            [
                "checking_evidence",
                "generating",
                "validating",
                "verifying_claim_support",
            ],
        )

    def test_scenario_uses_fact_pattern_instructions(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Người thành niên từ đủ mười tám tuổi trở lên.",
                "citations": [
                    {
                        "chunk_id": str(self.chunk_id),
                        "quote": self.text,
                    }
                ],
            }
        )

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-6-luna",
                    "OPENROUTER_API_KEY": "test-key",
                    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ),
            patch(
                "app.answering._request_completion",
                return_value=completion,
            ) as request,
            patch(
                "app.answering._request_support_verification",
                return_value=self._support_completion(True),
            ),
        ):
            result = answer_from_context(
                "Tình huống: một người đủ 18 tuổi. "
                "Vấn đề: người đó có thành niên không?",
                self.context,
                scenario=True,
                conversation_context="Người dùng nói người mua 14 tuổi.",
            )

        self.assertEqual(result.status, "answered")
        self.assertEqual(
            request.call_args.kwargs["system_prompt"],
            SCENARIO_SYSTEM_PROMPT,
        )
        self.assertEqual(
            request.call_args.kwargs["conversation_context"],
            "Người dùng nói người mua 14 tuổi.",
        )

    def test_unsupported_legal_claim_is_demoted_without_citations(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Người thành niên có thể ký mọi giao dịch.",
                "citations": [
                    {"chunk_id": str(self.chunk_id), "quote": self.text}
                ],
            }
        )
        usage = SimpleNamespace(prompt_tokens=12, completion_tokens=4)

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-6-luna",
                    "OPENROUTER_API_KEY": "test-key",
                    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ),
            patch("app.answering._request_completion", return_value=completion),
            patch(
                "app.answering._request_support_verification",
                return_value=self._support_completion(False, usage=usage),
            ),
        ):
            result = answer_from_context("Có thể ký mọi giao dịch không?", self.context)

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.error_code, "unsupported_legal_claims")
        self.assertEqual(result.citations, ())
        self.assertNotIn("có thể ký mọi giao dịch", result.answer)
        self.assertEqual(result.prompt_tokens, 12)
        self.assertEqual(result.completion_tokens, 4)

    def test_scenario_unsupported_answer_is_rewritten_and_reverified_once(self):
        original = self._completion(
            {
                "status": "answered",
                "answer": "Người thành niên có thể ký mọi giao dịch.",
                "citations": [{"chunk_id": str(self.chunk_id)}],
            },
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4),
        )
        repaired = self._completion(
            {
                "status": "answered",
                "answer": "Nguồn chỉ xác định người thành niên từ đủ 18 tuổi.",
                "citations": [{"chunk_id": str(self.chunk_id)}],
            },
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=5),
        )
        first_check = self._support_completion(
            False,
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
        )
        second_check = self._support_completion(
            True,
            usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2),
        )
        progress = []

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-6-luna",
                    "OPENROUTER_API_KEY": "test-key",
                    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ),
            patch(
                "app.answering._request_completion",
                side_effect=[original, repaired],
            ) as generate,
            patch(
                "app.answering._request_support_verification",
                side_effect=[first_check, second_check],
            ) as verify,
        ):
            result = answer_from_context(
                "Điều kiện tuổi là gì?",
                self.context,
                scenario=True,
                on_progress=progress.append,
            )

        self.assertEqual(result.status, "answered")
        self.assertEqual(result.answer, "Nguồn chỉ xác định người thành niên từ đủ 18 tuổi.")
        self.assertEqual(generate.call_count, 2)
        self.assertIn("Bản nháp cần rà soát", generate.call_args.args[0])
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(result.prompt_tokens, 29)
        self.assertEqual(result.completion_tokens, 13)
        self.assertIn("repairing_unsupported_answer", progress)
        self.assertIn("verifying_repaired_claim_support", progress)

    def test_scenario_still_fails_closed_when_repaired_answer_is_unsupported(self):
        original = self._completion(
            {
                "status": "answered",
                "answer": "Người thành niên có thể ký mọi giao dịch.",
                "citations": [{"chunk_id": str(self.chunk_id)}],
            }
        )
        repaired = self._completion(
            {
                "status": "answered",
                "answer": "Bản sửa vẫn đưa ra kết luận quá rộng.",
                "citations": [{"chunk_id": str(self.chunk_id)}],
            }
        )

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-6-luna",
                    "OPENROUTER_API_KEY": "test-key",
                    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ),
            patch(
                "app.answering._request_completion",
                side_effect=[original, repaired],
            ),
            patch(
                "app.answering._request_support_verification",
                side_effect=[
                    self._support_completion(False),
                    self._support_completion(False),
                ],
            ),
        ):
            result = answer_from_context(
                "Điều kiện tuổi là gì?",
                self.context,
                scenario=True,
            )

        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(
            result.error_code,
            "unsupported_legal_claims_after_repair",
        )
        self.assertEqual(result.citations, ())
        self.assertNotIn("Bản sửa vẫn đưa ra kết luận", result.answer)

    def test_support_verifier_invalid_output_is_fail_closed(self):
        invalid_completion = self._completion({"supported": "yes"})

        result = _validate_support_completion(invalid_completion)

        self.assertIsNone(result.supported)
        self.assertEqual(result.error_code, "support_invalid_decision")

    def test_support_verifier_accepts_minimal_boolean_response(self):
        result = _validate_support_completion(self._completion({"supported": True}))

        self.assertTrue(result.supported)
        self.assertIsNone(result.error_code)

    def test_support_verifier_failure_does_not_return_generated_answer(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Người thành niên từ đủ mười tám tuổi trở lên.",
                "citations": [
                    {"chunk_id": str(self.chunk_id), "quote": self.text}
                ],
            }
        )

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-6-luna",
                    "OPENROUTER_API_KEY": "test-key",
                    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ),
            patch("app.answering._request_completion", return_value=completion),
            patch(
                "app.answering._request_support_verification",
                side_effect=ValueError("verifier unavailable"),
            ),
        ):
            result = answer_from_context("Điều kiện tuổi là gì?", self.context)

        self.assertEqual(result.status, "provider_error")
        self.assertEqual(result.error_code, "support_verifier_configuration_error")
        self.assertIsNone(result.answer)
        self.assertEqual(result.citations, ())

    def test_truncated_support_verifier_is_retried_once_with_more_tokens(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Người thành niên từ đủ mười tám tuổi trở lên.",
                "citations": [{"chunk_id": str(self.chunk_id)}],
            }
        )
        truncated = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(content='{"supported":'),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=400),
        )
        verified = self._support_completion(
            True,
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=8),
        )

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-6-luna",
                    "OPENROUTER_API_KEY": "test-key",
                    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ),
            patch("app.answering._request_completion", return_value=completion),
            patch(
                "app.answering._request_support_verification",
                side_effect=[truncated, verified],
            ) as verify,
        ):
            result = answer_from_context("Điều kiện tuổi là gì?", self.context)

        self.assertEqual(result.status, "answered")
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(verify.call_args_list[0].kwargs["max_tokens"], 400)
        self.assertEqual(verify.call_args_list[1].kwargs["max_tokens"], 4000)
        self.assertEqual(result.prompt_tokens, 21)
        self.assertEqual(result.completion_tokens, 408)

    def test_support_verifier_still_fails_closed_after_retry_is_truncated(self):
        completion = self._completion(
            {
                "status": "answered",
                "answer": "Người thành niên từ đủ mười tám tuổi trở lên.",
                "citations": [{"chunk_id": str(self.chunk_id)}],
            }
        )
        truncated = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(content='{"supported":'),
                )
            ],
            usage=None,
        )

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "openai/gpt-6-luna",
                    "OPENROUTER_API_KEY": "test-key",
                    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
                },
            ),
            patch("app.answering._request_completion", return_value=completion),
            patch(
                "app.answering._request_support_verification",
                side_effect=[truncated, truncated],
            ) as verify,
        ):
            result = answer_from_context("Điều kiện tuổi là gì?", self.context)

        self.assertEqual(verify.call_count, 2)
        self.assertEqual(result.status, "invalid_model_output")
        self.assertEqual(result.error_code, "support_truncated_completion")
        self.assertIsNone(result.answer)
        self.assertEqual(result.citations, ())

    def test_support_verifier_receives_answer_and_database_evidence(self):
        client = MagicMock()
        client.__enter__.return_value = client
        answer = self._completion(
            {
                "status": "answered",
                "answer": "Câu trả lời",
                "citations": [
                    {"chunk_id": str(self.chunk_id), "quote": self.text}
                ],
            }
        )
        answer_result = _validate_completion(answer, self.context, "model")

        with patch("app.answering.OpenAI", return_value=client):
            _request_support_verification(
                "Câu hỏi hiện tại",
                answer_result,
                self.context,
                model="model",
                api_key="test-key",
                base_url="https://provider.invalid/v1",
            )

        messages = client.chat.completions.create.call_args.kwargs["messages"]
        user_payload = json.loads(messages[1]["content"])
        self.assertEqual(user_payload["question"], "Câu hỏi hiện tại")
        self.assertEqual(user_payload["answer"], "Câu trả lời")
        self.assertEqual(user_payload["evidence"]["chunks"][0]["text"], self.text)
        self.assertEqual(
            json.dumps(user_payload["evidence"], ensure_ascii=False, separators=(",", ":")),
            _render(list(self.context.items)),
        )
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["max_tokens"], 400)

    def test_conversation_memory_is_separate_from_legal_evidence(self):
        client = MagicMock()
        client.__enter__.return_value = client
        context = replace(self.context, scope_note="Giới hạn tài liệu đã nạp.")

        with patch("app.answering.OpenAI", return_value=client):
            _request_completion(
                "Câu hỏi hiện tại",
                context,
                model="model",
                api_key="test-key",
                base_url="https://provider.invalid/v1",
                conversation_context="Lời khai trong session cũ.",
            )

        messages = client.chat.completions.create.call_args.kwargs["messages"]
        user_payload = json.loads(messages[1]["content"])
        self.assertEqual(
            user_payload["conversation_memory"],
            "Lời khai trong session cũ.",
        )
        self.assertEqual(
            user_payload["evidence_scope_note"],
            "Giới hạn tài liệu đã nạp.",
        )
        self.assertEqual(
            json.dumps(user_payload["evidence"], ensure_ascii=False, separators=(",", ":")),
            _render(list(context.items)),
        )
        self.assertEqual(user_payload["evidence"]["chunks"][0]["text"], self.text)
        self.assertNotEqual(
            user_payload["conversation_memory"],
            user_payload["evidence"]["chunks"][0]["text"],
        )


if __name__ == "__main__":
    unittest.main()
