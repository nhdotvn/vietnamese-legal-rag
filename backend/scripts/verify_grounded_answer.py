"""Verify one live answer and fail-closed cases against the stored corpus."""

from app.answering import answer_from_context, answer_question
from app.evidence import build_evidence_context
from app.scenario_answering import answer_situation


def main() -> None:
    supported_question = (
        "Theo Bộ luật Dân sự, từ độ tuổi nào một người được xem là "
        "người thành niên?"
    )
    supported_answer = answer_question(
        supported_question,
        mode="hybrid",
    )
    supported_context = supported_answer.evidence_context
    assert supported_answer.status == "answered", (
        supported_answer.status,
        supported_answer.error_code,
        supported_answer.error_type,
    )
    assert supported_context is not None and supported_context.items
    assert supported_answer.citations
    assert all(
        citation.quote
        in next(
            item.text
            for item in supported_context.items
            if item.chunk_id == citation.chunk_id
        )
        for citation in supported_answer.citations
    )

    missing_question = (
        "Điều 463 Bộ luật Dân sự quy định hợp đồng vay tài sản thế nào?"
    )
    missing_context = build_evidence_context(missing_question, [])
    missing_answer = answer_from_context(missing_question, missing_context)
    assert missing_answer.status == "insufficient_evidence"
    assert not missing_answer.citations

    out_of_corpus_question = (
        "Theo Bộ luật Lao động, người làm việc đủ 12 tháng được nghỉ phép "
        "năm bao nhiêu ngày?"
    )
    out_of_corpus_answer = answer_question(
        out_of_corpus_question,
        mode="hybrid",
    )
    assert out_of_corpus_answer.status == "insufficient_evidence", (
        out_of_corpus_answer.status,
        out_of_corpus_answer.error_code,
    )

    ambiguous_question = "Điều 20 quy định người thành niên thế nào?"
    ambiguous_context = build_evidence_context(ambiguous_question, [])
    ambiguous_answer = answer_from_context(
        ambiguous_question,
        ambiguous_context,
    )
    assert ambiguous_answer.status == "needs_clarification"
    assert not ambiguous_answer.citations

    situation = (
        "Một doanh nghiệp muốn dùng ảnh khách hàng trong quảng cáo. "
        "Có cần xin phép không? Ngoài ra, người lao động làm đủ 12 tháng "
        "thì theo Bộ luật Lao động được nghỉ phép năm bao nhiêu ngày?"
    )
    situation_answer = answer_situation(situation, mode="hybrid")
    situation_statuses = tuple(
        {
            "question": issue.question,
            "search_query": issue.search_query,
            "status": issue.result.status,
            "error_code": issue.result.error_code,
            "answer": issue.result.answer,
        }
        for issue in situation_answer.issues
    )
    assert len(situation_answer.issues) >= 2, (
        situation_answer.status,
        situation_answer.error_code,
    )
    assert any(
        issue.result.status == "answered"
        for issue in situation_answer.issues
    ), situation_statuses
    assert any(
        issue.result.status == "insufficient_evidence"
        for issue in situation_answer.issues
    ), situation_statuses
    for issue in situation_answer.issues:
        context = issue.result.evidence_context
        if issue.result.status == "answered":
            assert context is not None
            context_ids = {item.chunk_id for item in context.items}
            assert all(
                citation.chunk_id in context_ids
                for citation in issue.result.citations
            )

    missing_fact_situation = answer_situation(
        "Theo Điều 21 Bộ luật Dân sự, một người 14 tuổi tự mua một vật dụng. "
        "Giao dịch này có hiệu lực không?",
        mode="hybrid",
    )
    assert len(missing_fact_situation.issues) == 1, (
        missing_fact_situation.status,
        missing_fact_situation.error_code,
    )
    assert (
        missing_fact_situation.issues[0].result.status
        == "needs_clarification"
    ), (
        missing_fact_situation.issues[0].result.status,
        missing_fact_situation.issues[0].result.error_code,
        missing_fact_situation.issues[0].result.answer,
    )

    print("Grounded-answer integration checks passed.")
    print(f"Configured model response: {supported_answer.model}")
    print(f"Answer: {supported_answer.answer}")
    print(
        "Verified citations: "
        f"{len(supported_answer.citations)}; prompt tokens="
        f"{supported_answer.prompt_tokens}; completion tokens="
        f"{supported_answer.completion_tokens}"
    )
    print(
        "Out-of-corpus Article 463: insufficient_evidence without LLM call"
    )
    print(
        "Out-of-corpus Labor Code question: "
        f"{out_of_corpus_answer.status} after model assessment"
    )
    print("Ambiguous Article 20: needs_clarification without LLM call")
    print(
        "Situation issue statuses: "
        f"{situation_statuses}"
    )
    print(f"Situation answer: {situation_answer.answer}")
    print(
        "Missing-decisive-fact situation: "
        f"{missing_fact_situation.issues[0].result.status}; "
        f"{missing_fact_situation.issues[0].result.answer}"
    )


if __name__ == "__main__":
    main()
