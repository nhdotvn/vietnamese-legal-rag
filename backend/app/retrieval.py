from dataclasses import dataclass
from uuid import UUID
from datetime import date
from app.validity import application_date, document_filter

from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
)
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from app.database import engine
from app.embedding import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    embed_texts,
)
from app.models import LegalChunk, LegalDocument
from app.observability import traced
from app.vector_store import (
    QDRANT_COLLECTION,
    search_client,
)


@dataclass(frozen=True)
class RetrievalResult:
    chunk_id: UUID
    parent_id: UUID
    score: float

    document_title: str
    document_number: str | None
    source_filename: str

    child_label: str | None
    child_content: str
    page_start: int | None
    page_end: int | None

    parent_label: str | None
    parent_heading: str


@traced("retrieval.dense")
def retrieve(
    question: str,
    top_k: int = 5,
    applied_on: date | None = None,
    *, query_vector: list[float] | None = None,
) -> list[RetrievalResult]:
    question = question.strip()

    if not question:
        raise ValueError("Câu hỏi không được rỗng.")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k phải nằm trong khoảng 1-20.")

    day = applied_on or application_date(question)
    allowed = document_filter(day) if day else None
    if allowed is None:
        return []
    client = search_client()
    question_vector = query_vector if query_vector is not None else embed_texts([question])[0]

    response = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=question_vector,
        query_filter=Filter(
            must=[
                allowed,
                FieldCondition(
                    key="embedding_model",
                    match=MatchValue(value=EMBEDDING_MODEL),
                ),
                FieldCondition(
                    key="embedding_dimensions",
                    match=MatchValue(value=EMBEDDING_DIMENSIONS),
                ),
            ]
        ),
        # Fetch a larger candidate pool so hidden, not-yet-ready uploads
        # do not crowd out already-ready legal documents.
        limit=20,
        with_payload=False,
        with_vectors=False,
    )

    hits = response.points

    if not hits:
        return []

    # Use the child UUID as the Qdrant point ID.
    child_ids = [UUID(str(hit.id)) for hit in hits]

    ParentChunk = aliased(LegalChunk)

    statement = (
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
    )

    results = []

    with Session(engine) as session:
        rows = session.execute(statement).all()
        rows_by_id = {
            child.id: (child, parent, document)
            for child, parent, document in rows
        }

        # Preserve the ranking returned by Qdrant.
        for hit, child_id in zip(hits, child_ids, strict=True):
            row = rows_by_id.get(child_id)

            if row is None:
                raise RuntimeError(
                    f"Point {child_id} không có child/parent hợp lệ "
                    "trong PostgreSQL. Cần kiểm tra đồng bộ dữ liệu."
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
            if len(results) >= top_k:
                break

    return results
