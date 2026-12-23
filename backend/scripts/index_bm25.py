import hashlib

from qdrant_client import models
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from app.bm25 import (
    BM25_SCHEMA,
    BM25_VECTOR_NAME,
    bm25_document,
)
from app.database import engine
from app.embedding import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from app.models import LegalChunk, LegalDocument
from app.vector_store import (
    QDRANT_COLLECTION,
    ensure_collection,
    get_qdrant_client,
)
from app.ingestion.indexing import build_embedding_input


BATCH_SIZE = 64


def main() -> None:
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
        .join(
            LegalDocument,
            LegalChunk.document_id == LegalDocument.id,
        )
        .join(
            ParentChunk,
            LegalChunk.parent_id == ParentChunk.id,
        )
        .where(
            LegalChunk.parent_id.is_not(None),
            ParentChunk.parent_id.is_(None),
            ParentChunk.document_id == LegalChunk.document_id,
        )
        .order_by(
            LegalDocument.title,
            LegalChunk.sequence,
            LegalChunk.id,
        )
    )

    with Session(engine) as session:
        rows = session.execute(statement).all()

    if not rows:
        raise RuntimeError("Database chưa có child.")

    client = get_qdrant_client()
    updated = 0
    skipped = 0

    try:
        # Add vectors to existing points.
        if not client.collection_exists(QDRANT_COLLECTION):
            raise RuntimeError(
                "Chưa có collection dense. Chạy index_chunks trước."
            )

        ensure_collection(client)

        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start : start + BATCH_SIZE]

            existing = client.retrieve(
                collection_name=QDRANT_COLLECTION,
                ids=[str(row.id) for row in batch],
                with_payload=True,
                with_vectors=True,
            )
            existing_by_id = {
                str(point.id): point for point in existing
            }

            pending = []

            for row in batch:
                point = existing_by_id.get(str(row.id))

                if point is None:
                    raise RuntimeError(
                        f"Child {row.id} chưa có point. "
                        "Chạy index_chunks trước."
                    )

                input_text = build_embedding_input(row)
                input_hash = hashlib.sha256(
                    input_text.encode("utf-8")
                ).hexdigest()

                payload = point.payload or {}
                vector_map = (
                    point.vector
                    if isinstance(point.vector, dict)
                    else {"": point.vector}
                )
                dense = vector_map.get("")

                if (
                    dense is None
                    or len(dense) != EMBEDDING_DIMENSIONS
                    or payload.get("embedding_model") != EMBEDDING_MODEL
                    or payload.get("embedding_dimensions")
                    != EMBEDDING_DIMENSIONS
                    or payload.get("embedding_input_sha256") != input_hash
                ):
                    raise RuntimeError(
                        f"Child {row.id}: dense vector thiếu hoặc "
                        "không khớp dữ liệu hiện tại. "
                        "Chạy index_chunks để đồng bộ trước."
                    )

                if (
                    BM25_VECTOR_NAME in vector_map
                    and payload.get("bm25_schema") == BM25_SCHEMA
                ):
                    skipped += 1
                    continue

                pending.append(
                    models.PointVectors(
                        id=str(row.id),
                        vector={
                            BM25_VECTOR_NAME: bm25_document(input_text)
                        },
                    )
                )

            if pending:
                # Update only BM25 and preserve dense vectors and payloads.
                client.update_vectors(
                    collection_name=QDRANT_COLLECTION,
                    points=pending,
                    wait=True,
                )

                client.set_payload(
                    collection_name=QDRANT_COLLECTION,
                    payload={"bm25_schema": BM25_SCHEMA},
                    points=[point.id for point in pending],
                    wait=True,
                )

                updated += len(pending)

            processed = min(start + BATCH_SIZE, len(rows))
            print(
                f"Đã kiểm tra {processed}/{len(rows)} "
                f"| Bổ sung BM25: {updated} "
                f"| Bỏ qua: {skipped}",
                flush=True,
            )

        print("Hoàn tất bổ sung BM25 cho các child hiện tại.")

    finally:
        client.close()


if __name__ == "__main__":
    main()
