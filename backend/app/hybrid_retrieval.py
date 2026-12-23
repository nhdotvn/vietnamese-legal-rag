from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict, dataclass, replace
from uuid import UUID
from datetime import date
from app.validity import application_date, document_filter

from qdrant_client import models
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from app import retrieval
from app.bm25 import (
    BM25_SCHEMA,
    BM25_VECTOR_NAME,
    bm25_document,
)
from app.database import engine
from app.models import LegalChunk, LegalDocument
from app.retrieval import RetrievalResult, retrieve
from app.observability import traced
from app.reranking import rerank_candidates
from app.retrieval_trace import record_ranking
from app.vector_store import (
    QDRANT_COLLECTION,
    search_client,
)


RRF_CONSTANT = 60


@dataclass(frozen=True)
class SearchResult(RetrievalResult):
    score_kind: str = "rrf"
    vector_rank: int | None = None
    keyword_rank: int | None = None


@traced("retrieval.keyword")
def keyword_retrieve(
    question: str,
    limit: int = 20,
    applied_on: date | None = None,
) -> list[RetrievalResult]:
    day = applied_on or application_date(question)
    allowed = document_filter(day) if day else None
    if allowed is None:
        return []
    client = search_client(sparse=True)
    response = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=bm25_document(question),
        using=BM25_VECTOR_NAME,
        query_filter=models.Filter(
            must=[
                allowed,
                models.FieldCondition(
                    key="bm25_schema",
                    match=models.MatchValue(value=BM25_SCHEMA),
                )
            ]
        ),
        limit=limit,
        with_payload=False,
        with_vectors=False,
    )

    hits = response.points

    if not hits:
        return []

    child_ids = [UUID(str(hit.id)) for hit in hits]
    ParentChunk = aliased(LegalChunk)

    with Session(engine) as session:
        rows = session.execute(
            select(LegalChunk, ParentChunk, LegalDocument)
            .join(
                ParentChunk,
                LegalChunk.parent_id == ParentChunk.id,
            )
            .join(
                LegalDocument,
                LegalChunk.document_id == LegalDocument.id,
            )
            .where(
                LegalChunk.id.in_(child_ids),
                ParentChunk.parent_id.is_(None),
                ParentChunk.document_id == LegalChunk.document_id,
            )
        ).all()

        rows_by_id = {
            child.id: (child, parent, document)
            for child, parent, document in rows
        }

        results = []

        for hit, child_id in zip(hits, child_ids, strict=True):
            row = rows_by_id.get(child_id)

            if row is None:
                raise RuntimeError(
                    f"Point {child_id} không có child/parent hợp lệ "
                    "trong PostgreSQL."
                )

            child, parent, document = row
            if document.ingestion_status != "ready":
                continue

            results.append(
                RetrievalResult(
                    chunk_id=child.id,
                    parent_id=parent.id,
                    score=float(hit.score),
                    document_title=document.title,
                    document_number=document.document_number,
                    source_filename=document.source_filename,
                    child_label=child.citation_label,
                    child_content=child.content,
                    page_start=child.page_start,
                    page_end=child.page_end,
                    parent_label=parent.citation_label,
                    parent_heading=parent.content,
                )
            )

        return results


@traced("retrieval.query")
def _unique_hits(hits):
    """Use each chunk's first occurrence so repeats cannot inflate its RRF weight."""
    unique = {}
    for hit in hits:
        unique.setdefault(hit.chunk_id, hit)
    return list(unique.values())


def _search_single_query(
    question: str,
    top_k: int = 7,
    mode: str = "hybrid",
    candidate_k: int = 20,
    applied_on: date | None = None,
    query_vector: list[float] | None = None,
) -> list[SearchResult]:
    question = question.strip()

    if not question:
        raise ValueError("Câu hỏi không được rỗng.")

    if mode not in {"vector", "keyword", "hybrid"}:
        raise ValueError("mode phải là vector, keyword hoặc hybrid.")

    # Retrieval returns up to 20 results.
    if not 1 <= top_k <= candidate_k <= 20:
        raise ValueError(
            "Cần thỏa mãn: 1 <= top_k <= candidate_k <= 20."
        )

    vector_results = []
    keyword_results = []

    if mode == "hybrid":
        # Preserve the caller's deadline, trace and usage collectors on the dense branch.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dense") as executor:
            dense = executor.submit(
                copy_context().run, retrieve, question=question, top_k=candidate_k,
                applied_on=applied_on, query_vector=query_vector,
            )
            keyword_results = keyword_retrieve(question=question, limit=candidate_k, applied_on=applied_on)
            vector_results = dense.result()
    elif mode == "vector":
        vector_results = retrieve(
            question=question, top_k=candidate_k, applied_on=applied_on, query_vector=query_vector,
        )
    else:
        keyword_results = keyword_retrieve(question=question, limit=candidate_k, applied_on=applied_on)

    vector_results = _unique_hits(vector_results)
    keyword_results = _unique_hits(keyword_results)
    vector_ranks = {
        result.chunk_id: rank
        for rank, result in enumerate(vector_results, start=1)
    }
    keyword_ranks = {
        result.chunk_id: rank
        for rank, result in enumerate(keyword_results, start=1)
    }

    if mode == "vector":
        return [
            SearchResult(
                **asdict(result),
                score_kind="cosine",
                vector_rank=vector_ranks[result.chunk_id],
            )
            for result in vector_results[:top_k]
        ]

    if mode == "keyword":
        return [
            SearchResult(
                **asdict(result),
                score_kind="bm25",
                keyword_rank=keyword_ranks[result.chunk_id],
            )
            for result in keyword_results[:top_k]
        ]

    return _fuse_results(vector_results, keyword_results, vector_ranks, keyword_ranks, top_k)


@traced("retrieval.fusion")
def _fuse_results(vector_results, keyword_results, vector_ranks, keyword_ranks, top_k):
    # Include each child only once in the combined results.
    results_by_id = {
        result.chunk_id: result
        for result in keyword_results + vector_results
    }

    fused_results = []

    for chunk_id, result in results_by_id.items():
        vector_rank = vector_ranks.get(chunk_id)
        keyword_rank = keyword_ranks.get(chunk_id)

        rrf_score = 0.0

        if vector_rank is not None:
            rrf_score += 1 / (RRF_CONSTANT + vector_rank)

        if keyword_rank is not None:
            rrf_score += 1 / (RRF_CONSTANT + keyword_rank)

        data = asdict(result)
        data["score"] = rrf_score

        fused_results.append(
            SearchResult(
                **data,
                score_kind="rrf",
                vector_rank=vector_rank,
                keyword_rank=keyword_rank,
            )
        )

    fused_results.sort(
        key=lambda result: (
            -result.score,
            str(result.chunk_id),
        )
    )

    return fused_results[:top_k]


@traced("retrieval.hybrid")
def search(
    question: str,
    top_k: int = 7,
    mode: str = "hybrid",
    candidate_k: int = 20,
    query_variants: Sequence[str] = (),
    rerank: bool = True,
    rerank_query: str | None = None,
    applied_on: date | None = None,
) -> list[SearchResult]:
    """Fuse phrasing rankings while giving the primary query more weight."""
    question = question.strip()

    if not question:
        raise ValueError("Câu hỏi không được rỗng.")

    if mode not in {"vector", "keyword", "hybrid"}:
        raise ValueError("mode phải là vector, keyword hoặc hybrid.")

    if not 1 <= top_k <= candidate_k <= 20:
        raise ValueError(
            "Cần thỏa mãn: 1 <= top_k <= candidate_k <= 20."
        )

    if rerank:
        top_k = min(top_k, 7)

    applied_on = applied_on or application_date(question)
    if applied_on is None:
        return []
    queries: list[str] = []
    seen_queries: set[str] = set()
    for candidate in (question, *query_variants):
        normalized = " ".join(candidate.split()).casefold()
        if normalized and normalized not in seen_queries:
            queries.append(candidate.strip())
            seen_queries.add(normalized)

    if len(queries) == 1:
        results = _search_single_query(
            queries[0],
            top_k=candidate_k,
            mode=mode,
            candidate_k=candidate_k, applied_on=applied_on,
        )
        record_ranking("query", results, query=queries[0], query_index=0)
        record_ranking("fusion", results)
        record_ranking("pool", results, top_k=top_k, rerank_query=rerank_query or question)
        ranked = rerank_candidates(rerank_query or question, results, top_k=top_k) if rerank else None
        selected = results[:top_k] if ranked is None else ranked
        record_ranking("selected", selected)
        return selected

    # Preserve the dense path's eligibility check before sending text to the provider.
    if mode != "keyword" and document_filter(applied_on) is None:
        return []
    vectors = retrieval.embed_texts(queries) if mode != "keyword" else [None] * len(queries)
    # Each task needs its own context. Consume futures in query order so ties,
    # weights, reserved slots and trace order are independent of scheduling.
    with ThreadPoolExecutor(max_workers=min(3, len(queries)), thread_name_prefix="variant") as executor:
        futures = [
            executor.submit(
                copy_context().run, _search_single_query, query, top_k=candidate_k,
                mode=mode, candidate_k=candidate_k, applied_on=applied_on, query_vector=vector,
            )
            for query, vector in zip(queries, vectors, strict=True)
        ]
        query_results = [future.result() for future in futures]

    scores: dict[UUID, float] = {}
    best_results: dict[UUID, SearchResult] = {}
    best_ranks: dict[UUID, int] = {}
    for query_index, (query, results) in enumerate(zip(queries, query_results, strict=True)):
        query_weight = 2 if query_index == 0 else 1
        record_ranking("query", results, query=query, query_index=query_index)
        for rank, result in enumerate(results, start=1):
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + (
                query_weight / (RRF_CONSTANT + rank)
            )
            if rank < best_ranks.get(result.chunk_id, candidate_k + 1):
                best_results[result.chunk_id] = result
                best_ranks[result.chunk_id] = rank

    fused_results = [
        replace(
            result,
            score=scores[chunk_id],
            score_kind="query_rrf",
            vector_rank=None,
            keyword_rank=None,
        )
        for chunk_id, result in best_results.items()
    ]
    fused_results.sort(
        key=lambda result: (-result.score, str(result.chunk_id))
    )

    # Preserve a small number of high-ranked hits from each deliberately
    # separated query angle. Pure RRF can otherwise bury a precise variant
    # beneath several broad-query distractors that recur across rankings.
    quotas = [1 if index < top_k else 0 for index in range(len(query_results))]
    reserved_ids: list[UUID] = []
    for results, quota in zip(query_results, quotas, strict=True):
        if quota <= 0:
            continue
        reserved_from_query = 0
        for result in results:
            if result.chunk_id in reserved_ids:
                continue
            reserved_ids.append(result.chunk_id)
            reserved_from_query += 1
            if reserved_from_query == quota:
                break

    results_by_id = {result.chunk_id: result for result in fused_results}
    ordered_ids = reserved_ids + [
        result.chunk_id
        for result in fused_results
        if result.chunk_id not in reserved_ids
    ]
    pool = [results_by_id[chunk_id] for chunk_id in ordered_ids[:candidate_k]]
    record_ranking("fusion", fused_results)
    record_ranking("pool", pool, top_k=top_k, rerank_query=rerank_query or question)
    ranked = rerank_candidates(rerank_query or question, pool, top_k=top_k) if rerank else None
    selected = pool[:top_k] if ranked is None else ranked
    record_ranking("selected", selected)
    return selected
