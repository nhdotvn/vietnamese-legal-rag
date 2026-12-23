"""Idempotent indexing helpers shared by the CLI and background worker."""

import hashlib
import math
from dataclasses import dataclass
from typing import Callable
from uuid import UUID

from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from app.bm25 import BM25_SCHEMA, BM25_VECTOR_NAME, bm25_document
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
    ensure_collection,
    get_qdrant_client,
)


BATCH_SIZE = 64
ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class IndexingResult:
    document_id: UUID | None
    indexed: int
    skipped: int
    total: int


def build_embedding_input(row) -> str:
    document_label = row.title
    if row.document_number:
        document_label += f" ({row.document_number})"

    return (
        f"Văn bản: {document_label}\n"
        f"Điều: {row.parent_heading}\n"
        f"Vị trí: {row.citation_label or 'Chưa có nhãn'}\n"
        f"Nội dung:\n{row.content}"
    )


def _load_child_rows(
    *, document_id: UUID | None = None, limit: int | None = None
):
    ParentChunk = aliased(LegalChunk)
    statement = (
        select(
            LegalChunk.id,
            LegalChunk.document_id,
            LegalChunk.parent_id,
            LegalChunk.citation_label,
            LegalChunk.page_start,
            LegalChunk.page_end,
            LegalChunk.content,
            LegalDocument.title,
            LegalDocument.document_number,
            ParentChunk.content.label("parent_heading"),
        )
        .join(LegalDocument, LegalChunk.document_id == LegalDocument.id)
        .join(ParentChunk, LegalChunk.parent_id == ParentChunk.id)
        .where(
            LegalChunk.parent_id.is_not(None),
            ParentChunk.parent_id.is_(None),
            ParentChunk.document_id == LegalChunk.document_id,
        )
        .order_by(LegalDocument.title, LegalChunk.sequence, LegalChunk.id)
    )
    if document_id is not None:
        statement = statement.where(LegalChunk.document_id == document_id)
    if limit is not None:
        statement = statement.limit(limit)
    with Session(engine) as session:
        return session.execute(statement).all()


@traced("ingestion.index")
def index_chunks(
    *,
    document_id: UUID | None = None,
    limit: int | None = None,
    on_progress: ProgressCallback | None = None,
    ensure_lease: Callable[[], None] | None = None,
) -> IndexingResult:
    if limit is not None and limit <= 0:
        raise ValueError("limit phải lớn hơn 0.")

    rows = _load_child_rows(document_id=document_id, limit=limit)
    if not rows:
        raise RuntimeError("Database chưa có child để index.")

    indexed = 0
    skipped = 0
    total = len(rows)
    client = get_qdrant_client()

    try:
        ensure_collection(client)
        for start in range(0, total, BATCH_SIZE):
            if ensure_lease:
                ensure_lease()
            batch = rows[start : start + BATCH_SIZE]
            existing = client.retrieve(
                collection_name=QDRANT_COLLECTION,
                ids=[str(row.id) for row in batch],
                with_payload=True,
                with_vectors=[BM25_VECTOR_NAME],
            )
            existing_payloads = {
                str(point.id): point.payload or {} for point in existing
            }
            existing_bm25_ids = {
                str(point.id)
                for point in existing
                if isinstance(point.vector, dict)
                and BM25_VECTOR_NAME in point.vector
            }

            pending = []
            for row in batch:
                input_text = build_embedding_input(row)
                input_hash = hashlib.sha256(
                    input_text.encode("utf-8")
                ).hexdigest()
                payload = existing_payloads.get(str(row.id), {})
                if (
                    payload.get("embedding_model") == EMBEDDING_MODEL
                    and payload.get("embedding_dimensions") == EMBEDDING_DIMENSIONS
                    and payload.get("embedding_input_sha256") == input_hash
                    and payload.get("bm25_schema") == BM25_SCHEMA
                    and str(row.id) in existing_bm25_ids
                ):
                    skipped += 1
                    continue
                pending.append((row, input_text, input_hash))

            if pending:
                vectors = embed_texts([item[1] for item in pending])
                points = []
                for (row, input_text, input_hash), vector in zip(
                    pending, vectors, strict=True
                ):
                    points.append(
                        PointStruct(
                            id=str(row.id),
                            vector={
                                "": vector,
                                BM25_VECTOR_NAME: bm25_document(input_text),
                            },
                            payload={
                                "chunk_id": str(row.id),
                                "document_id": str(row.document_id),
                                "parent_id": str(row.parent_id),
                                "document_title": row.title,
                                "document_number": row.document_number,
                                "citation_label": row.citation_label,
                                "page_start": row.page_start,
                                "page_end": row.page_end,
                                "embedding_model": EMBEDDING_MODEL,
                                "embedding_dimensions": EMBEDDING_DIMENSIONS,
                                "embedding_input_sha256": input_hash,
                                "bm25_schema": BM25_SCHEMA,
                            },
                        )
                    )
                if ensure_lease:
                    ensure_lease()
                client.upsert(
                    collection_name=QDRANT_COLLECTION,
                    points=points,
                    wait=True,
                )
                indexed += len(points)

            if on_progress is not None:
                on_progress(min(start + BATCH_SIZE, total), total)

    finally:
        client.close()

    return IndexingResult(
        document_id=document_id,
        indexed=indexed,
        skipped=skipped,
        total=total,
    )


@traced("ingestion.audit_index")
def audit_document_index(document_id: UUID, *, ensure_lease=None) -> None:
    """Verify persisted IDs, provenance and actual vectors before publication."""
    rows = _load_child_rows(document_id=document_id)
    if not rows:
        raise ValueError("no_indexable_children")
    client = get_qdrant_client()
    try:
        count = client.count(collection_name=QDRANT_COLLECTION,
            count_filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))]), exact=True).count
        if count != len(rows):
            raise RuntimeError("index_document_count_mismatch")
        for start in range(0, len(rows), BATCH_SIZE):
            if ensure_lease:
                ensure_lease()
            batch = rows[start:start+BATCH_SIZE]
            points = client.retrieve(collection_name=QDRANT_COLLECTION, ids=[str(row.id) for row in batch], with_vectors=True, with_payload=True)
            by_id = {str(point.id): point for point in points}
            if set(by_id) != {str(row.id) for row in batch}:
                raise RuntimeError("index_ids_mismatch")
            for row in batch:
                point = by_id[str(row.id)]
                payload = point.payload or {}
                dense = point.vector.get("") if isinstance(point.vector, dict) else None
                expected = {
                    "document_id": str(document_id), "parent_id": str(row.parent_id),
                    "chunk_id": str(row.id), "embedding_model": EMBEDDING_MODEL,
                    "embedding_dimensions": EMBEDDING_DIMENSIONS, "bm25_schema": BM25_SCHEMA,
                    "embedding_input_sha256": hashlib.sha256(build_embedding_input(row).encode()).hexdigest(),
                }
                if any(payload.get(key) != value for key, value in expected.items()):
                    raise RuntimeError("index_payload_mismatch")
                if not dense or len(dense) != EMBEDDING_DIMENSIONS or not all(math.isfinite(value) for value in dense):
                    raise RuntimeError("index_dense_invalid")
                if not isinstance(point.vector, dict) or BM25_VECTOR_NAME not in point.vector:
                    raise RuntimeError("index_sparse_missing")
    finally:
        client.close()
