import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from app.answering import AnswerCitation, AnswerResult
from app.evidence import EvidenceContext, EvidenceItem
from app.scenario_answering import (
    SCENARIO_PLANNER_PROMPT,
    _InvalidIssuePlan,
    _issue_search_query_variants,
    _parse_issue_plan,
    PlannedIssue,
    answer_situation,
)


def _completion(payload):
    message = SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
    choice = SimpleNamespace(finish_reason="stop", message=message)
    return SimpleNamespace(
        choices=[choice],
        model="openai/gpt-6-luna",
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
    )


def _context(chunk_id, text):
    item = EvidenceItem(
        chunk_id=chunk_id,
        parent_id=uuid4(),
        document_id=uuid4(),
        document_title="Bộ luật Dân sự 2015",
        document_number="91/2015/QH13",
        source_filename="civil.pdf",
        article_label="Điều 32",
        article_heading="Điều 32. Quyền của cá nhân đối với hình ảnh",
        child_label="Điều 32, Khoản 1",
        page_start=12,
        page_end=12,
        text=text,
        score=0.8,
        score_kind="rrf",
        retrieval_rank=1,
        origin="retrieval",
    )
    return EvidenceContext(
        items=(item,),
        rendered_text=text,
        token_upper_bound=100,
        max_token_upper_bound=12_000,
        requested_articles=(),
        omitted_chunk_ids=(),
        status="ready",
    )


class ScenarioAnsweringTest(unittest.TestCase):
    def test_invalid_retrieval_options_fail_before_planning(self):
        with patch("app.scenario_answering._request_issue_plan") as request:
            with self.assertRaises(ValueError):
                answer_situation("Tình huống.", mode="invalid")

        request.assert_not_called()

    def test_issue_plan_requires_one_to_three_searchable_issues(self):
        parsed = _parse_issue_plan(
            _completion(
                {
                    "issues": [
                        {
                            "question": "Có cần xin phép?",
                            "search_query": "quyền đối với hình ảnh",
                            "search_query_variants": [
                                "quyền hình ảnh cá nhân khi sử dụng quảng cáo"
                            ],
                        },
                        {
                            "question": "Có phải trả thù lao?",
                            "search_query": "sử dụng hình ảnh trả thù lao",
                        },
                    ]
                }
            )
        )

        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[1].search_query, "sử dụng hình ảnh trả thù lao")
        self.assertEqual(
            parsed[0].search_query_variants,
            ("quyền hình ảnh cá nhân khi sử dụng quảng cáo",),
        )

    def test_issue_plan_rejects_more_than_two_query_variants(self):
        with self.assertRaises(_InvalidIssuePlan) as raised:
            _parse_issue_plan(
                _completion(
                    {
                        "issues": [
                            {
                                "question": "Có cần xin phép?",
                                "search_query": "quyền đối với hình ảnh",
                                "search_query_variants": ["a", "b", "c"],
                            }
                        ]
                    }
                )
            )
        self.assertEqual(
            raised.exception.code,
            "invalid_search_query_variants",
        )

    def test_email_situation_adds_statutory_validity_and_form_queries(self):
        issue = PlannedIssue(
            question="Thỏa thuận qua email có hiệu lực và đúng hình thức không?",
            search_query="mua bán qua email không có giấy ký tay",
            search_query_variants=("điều kiện có hiệu lực giao dịch dân sự", "thông điệp dữ liệu"),
        )

        variants = _issue_search_query_variants(issue)

        self.assertEqual(len(variants), 2)
        self.assertIn("điều kiện có hiệu lực giao dịch dân sự", variants[0])
        self.assertIn("thông điệp dữ liệu", variants[1])

    def test_minor_daily_transaction_adds_age_specific_statutory_terms(self):
        issue = PlannedIssue(
            question=(
                "Một bạn 14 tuổi mua đồ ăn trưa và đồ dùng học tập; "
                "đây có phải nhu cầu sinh hoạt hằng ngày phù hợp lứa tuổi?"
            ),
            search_query="giao dịch của người 14 tuổi mua hàng",
            search_query_variants=("đủ 6 tuổi đến chưa đủ 15 tuổi, sinh hoạt hàng ngày",),
        )

        variants = _issue_search_query_variants(issue)

        self.assertIn("đủ 6 tuổi đến chưa đủ 15 tuổi", variants[0])
        self.assertIn("sinh hoạt hàng ngày", variants[0])

        with self.assertRaises(_InvalidIssuePlan) as raised:
            _parse_issue_plan(_completion({"issues": []}))
        self.assertEqual(raised.exception.code, "invalid_issue_count")

    def test_issue_plan_deduplicates_exact_duplicate_question_and_query(self):
        duplicate = {
            "question": "Có cần xin phép sử dụng ảnh?",
            "search_query": "quyền đối với hình ảnh",
        }
        parsed = _parse_issue_plan(
            _completion(
                {
                    "issues": [
                        duplicate,
                        {**duplicate},
                        {
                            "question": "Có phải trả thù lao?",
                            "search_query": "thù lao sử dụng hình ảnh",
                        },
                    ]
                }
            )
        )

        self.assertEqual(len(parsed), 2)
        self.assertIn("gộp chúng vào một vấn đề", SCENARIO_PLANNER_PROMPT)
        self.assertIn("hệ quả pháp lý độc lập", SCENARIO_PLANNER_PROMPT)

    def test_issue_plan_rejects_more_than_three_issues(self):
        payload = {
            "issues": [
                {"question": f"Vấn đề {index}", "search_query": f"query {index}"}
                for index in range(4)
            ]
        }

        with self.assertRaises(_InvalidIssuePlan) as raised:
            _parse_issue_plan(_completion(payload))

        self.assertEqual(raised.exception.code, "invalid_issue_count")

    def test_situation_retrieves_and_answers_each_issue_separately(self):
        first_id = uuid4()
        second_id = uuid4()
        first_context = _context(first_id, "Sử dụng hình ảnh phải được đồng ý.")
        second_context = _context(second_id, "Công khai thông tin cần có căn cứ.")
        first_result = AnswerResult(
            status="answered",
            answer="Cần có sự đồng ý.",
            citations=(
                AnswerCitation(
                    chunk_id=first_id,
                    document_title="Bộ luật Dân sự 2015",
                    document_number="91/2015/QH13",
                    article_label="Điều 32",
                    child_label="Điều 32, Khoản 1",
                    page_start=12,
                    page_end=12,
                    quote="Sử dụng hình ảnh phải được đồng ý.",
                ),
            ),
            evidence_status="ready",
            model="openai/gpt-6-luna",
            prompt_tokens=30,
            completion_tokens=12,
            evidence_context=first_context,
        )
        second_result = AnswerResult(
            status="answered",
            answer="Cần căn cứ theo nguồn đã nạp.",
            citations=(
                AnswerCitation(
                    chunk_id=second_id,
                    document_title="Bộ luật Dân sự 2015",
                    document_number="91/2015/QH13",
                    article_label="Điều 38",
                    child_label="Điều 38, Khoản 2",
                    page_start=14,
                    page_end=14,
                    quote="Công khai thông tin cần có căn cứ.",
                ),
            ),
            evidence_status="ready",
            model="openai/gpt-6-luna",
            prompt_tokens=30,
            completion_tokens=12,
            evidence_context=second_context,
        )
        plan = _completion(
            {
                "issues": [
                    {
                        "question": "Có cần xin phép dùng hình ảnh?",
                        "search_query": "quyền đối với hình ảnh cá nhân",
                        "search_query_variants": [
                            "quyền hình ảnh cá nhân khi dùng quảng cáo"
                        ],
                    },
                    {
                        "question": "Cần điều kiện gì để công khai đời tư?",
                        "search_query": "đời sống riêng tư công khai thông tin",
                    },
                ]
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
                "app.scenario_answering._request_issue_plan",
                return_value=plan,
            ),
            patch(
                "app.hybrid_retrieval.search",
                side_effect=lambda query, **kw: ["hit-two" if "riêng tư" in query else "hit-one"],
            ) as search,
            patch(
                "app.evidence.build_evidence_context",
                side_effect=lambda q, hits, **kw: first_context if hits == ["hit-one"] else second_context,
            ),
            patch(
                "app.scenario_answering.answer_from_context",
                side_effect=lambda q, ctx, **kw: first_result if ctx is first_context else second_result,
            ) as generate,
        ):
            result = answer_situation(
                "Một công ty dùng ảnh khách hàng và công khai thông tin đời tư.",
                mode="keyword",
            )

        self.assertEqual(result.status, "answered")
        self.assertEqual(len(result.issues), 2)
        self.assertEqual(search.call_count, 2)
        self.assertCountEqual(
            [call.kwargs["query_variants"] for call in search.call_args_list],
            [("quyền hình ảnh cá nhân khi dùng quảng cáo",), ("Cần điều kiện gì để công khai đời tư?",)],
        )
        self.assertEqual(generate.call_count, 2)
        self.assertTrue(generate.call_args_list[0].kwargs["scenario"])
        self.assertEqual(
            result.issues[0].result.citations[0].chunk_id,
            first_id,
        )
        self.assertEqual(
            result.issues[1].result.citations[0].chunk_id,
            second_id,
        )
        self.assertEqual(result.prompt_tokens, 80)
        self.assertIn("Phần 2:", result.answer)
        self.assertNotIn("Vấn đề 1:", result.answer)
        self.assertNotIn("Trạng thái:", result.answer)
        self.assertNotIn("Có cần xin phép dùng hình ảnh?", result.answer)

    def test_single_issue_clarification_does_not_expose_planner_question(self):
        plan = _completion(
            {
                "issues": [
                    {
                        "question": "Người dùng muốn được hỗ trợ trả lời câu hỏi pháp luật cụ thể nào?",
                        "search_query": "câu hỏi pháp luật cụ thể của người dùng",
                    }
                ]
            }
        )
        clarification = AnswerResult(
            status="needs_clarification",
            answer="Được chứ. Bạn gửi câu hỏi pháp luật hoặc tình huống cụ thể nhé.",
            citations=(),
            evidence_status="ready",
            model="model",
        )
        context = _context(uuid4(), "Một đoạn căn cứ không liên quan.")

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "model",
                    "OPENROUTER_API_KEY": "test-key",
                },
            ),
            patch(
                "app.scenario_answering._request_issue_plan",
                return_value=plan,
            ),
            patch("app.hybrid_retrieval.search", return_value=["hit"]),
            patch(
                "app.evidence.build_evidence_context",
                return_value=context,
            ),
            patch(
                "app.scenario_answering.answer_from_context",
                return_value=clarification,
            ),
        ):
            result = answer_situation("Tôi muốn được hỗ trợ về pháp luật.")

        self.assertEqual(
            result.answer,
            "Được chứ. Bạn gửi câu hỏi pháp luật hoặc tình huống cụ thể nhé.",
        )
        self.assertNotIn("Người dùng muốn", result.answer)
        self.assertNotIn("Trạng thái:", result.answer)

    def test_mixed_issue_outcomes_are_reported_as_partial(self):
        ready_id = uuid4()
        ready_context = _context(ready_id, "Có căn cứ.")
        answered = AnswerResult(
            status="answered",
            answer="Có căn cứ.",
            citations=(),
            evidence_status="ready",
            model="model",
            evidence_context=ready_context,
        )
        refused = AnswerResult(
            status="insufficient_evidence",
            answer="Chưa đủ căn cứ.",
            citations=(),
            evidence_status="no_evidence",
            model=None,
        )
        plan = _completion(
            {
                "issues": [
                    {"question": "Q1", "search_query": "query one"},
                    {"question": "Q2", "search_query": "query two"},
                ]
            }
        )

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_MODEL": "model",
                    "OPENROUTER_API_KEY": "test-key",
                },
            ),
            patch(
                "app.scenario_answering._request_issue_plan",
                return_value=plan,
            ),
            patch("app.hybrid_retrieval.search", side_effect=[[], []]),
            patch(
                "app.evidence.build_evidence_context",
                side_effect=[ready_context, ready_context],
            ),
            patch(
                "app.scenario_answering.answer_from_context",
                side_effect=[answered, refused],
            ),
        ):
            result = answer_situation("Tình huống có hai vấn đề.")

        self.assertEqual(result.status, "partially_answered")
        self.assertEqual(len(result.issues), 2)


if __name__ == "__main__":
    unittest.main()
