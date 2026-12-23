"""Read-only integration checks for the PostgreSQL-backed evidence context."""

from app.answering import answer_from_context
from app.evidence import build_evidence_context
from app.hybrid_retrieval import search


def main() -> None:
    civil_short_name_question = "Điều 1 của luật dân sự là gì?"
    civil_short_name_context = build_evidence_context(
        civil_short_name_question,
        retrieval_results=[],
    )
    assert civil_short_name_context.status == "ready", civil_short_name_context.status
    assert civil_short_name_context.items
    assert all(
        item.article_label == "Điều 1"
        and item.document_title == "Bộ luật Dân sự 2015"
        for item in civil_short_name_context.items
    )

    follow_up_context = build_evidence_context(
        "Điều 5 là gì?",
        retrieval_results=[],
        prior_user_questions=(civil_short_name_question,),
    )
    assert follow_up_context.status == "ready", follow_up_context.status
    assert follow_up_context.items
    assert all(
        item.article_label == "Điều 5"
        and item.document_title == "Bộ luật Dân sự 2015"
        for item in follow_up_context.items
    )
    last_article_context = build_evidence_context(
        "Điều cuối cùng là gì?",
        retrieval_results=[],
        prior_user_questions=(civil_short_name_question,),
    )
    assert last_article_context.status == "ready", last_article_context.status
    assert all(
        item.article_label == "Điều 364"
        and item.document_title == "Bộ luật Dân sự 2015"
        for item in last_article_context.items
    )
    assert last_article_context.requested_articles[0].article_number == 364
    assert last_article_context.scope_note

    ambiguous_last_context = build_evidence_context(
        "Điều cuối cùng là gì?",
        retrieval_results=[],
    )
    assert ambiguous_last_context.status == "article_ambiguous"
    clarification = answer_from_context(
        "Điều cuối cùng là gì?",
        ambiguous_last_context,
    )
    assert clarification.status == "needs_clarification"
    assert "Bạn muốn hỏi văn bản nào?" in clarification.answer

    in_corpus_question = (
        "Theo Bộ luật Dân sự, Điều 20 quy định người thành niên thế nào?"
    )
    article_context = build_evidence_context(
        in_corpus_question,
        retrieval_results=[],
    )
    assert article_context.status == "ready", article_context.status
    assert article_context.items
    assert all(
        item.article_label == "Điều 20"
        and item.document_title == "Bộ luật Dân sự 2015"
        for item in article_context.items
    )
    assert len({item.chunk_id for item in article_context.items}) == len(
        article_context.items
    )
    assert article_context.token_upper_bound <= (
        article_context.max_token_upper_bound
    )

    out_of_corpus_question = (
        "Điều 463 Bộ luật Dân sự quy định hợp đồng vay tài sản thế nào?"
    )
    nearest_hits = search(
        out_of_corpus_question,
        top_k=5,
        mode="keyword",
        candidate_k=20,
    )
    assert nearest_hits, "Mong đợi retrieval trả ứng viên gần nghĩa để kiểm tra lọc."
    missing_article_context = build_evidence_context(
        out_of_corpus_question,
        nearest_hits,
    )
    assert missing_article_context.status == "article_not_found"
    assert not missing_article_context.items
    assert missing_article_context.requested_articles[0].status == "not_found"

    ordinary_question = "Người thành niên theo quy định dân sự"
    ordinary_hits = search(
        ordinary_question,
        top_k=5,
        mode="keyword",
        candidate_k=20,
    )
    assert ordinary_hits, "Không có kết quả keyword để kiểm tra deduplication."
    ordinary_context = build_evidence_context(
        ordinary_question,
        [*ordinary_hits, ordinary_hits[0]],
    )
    included_ids = [item.chunk_id for item in ordinary_context.items]
    assert len(included_ids) == len(set(included_ids))

    bounded_context = build_evidence_context(
        ordinary_question,
        ordinary_hits,
        max_token_upper_bound=1,
    )
    assert bounded_context.status == "context_limit_reached"
    assert bounded_context.token_upper_bound <= 1

    print("Evidence context integration checks passed.")
    print(
        "Civil-code shorthand Article 1 children: "
        f"{len(civil_short_name_context.items)}"
    )
    print(
        "Follow-up Article 5 civil-code children: "
        f"{len(follow_up_context.items)}"
    )
    print(
        "Civil-code highest available article: "
        f"{last_article_context.requested_articles[0].article_number}"
    )
    print("Unscoped last-article question asks which document: verified")
    print(f"Exact in-corpus Article 20 children: {len(article_context.items)}")
    print(
        "Out-of-corpus Article 463 retrieval candidates suppressed: "
        f"{len(nearest_hits)}"
    )
    print(f"Ordinary retrieval hits deduplicated: {len(ordinary_context.items)}")
    print(
        "Article 20 UTF-8 byte upper bound: "
        f"{article_context.token_upper_bound}/"
        f"{article_context.max_token_upper_bound}"
    )


if __name__ == "__main__":
    main()
