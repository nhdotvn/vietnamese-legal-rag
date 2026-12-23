"""Read-only audit of PostgreSQL legal chunks and their Qdrant points."""

import hashlib
import math
from collections import Counter

from qdrant_client import models
from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from app.bm25 import BM25_SCHEMA, BM25_VECTOR_NAME
from app.database import engine
from app.embedding import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from app.models import LegalChunk, LegalDocument
from app.vector_store import QDRANT_COLLECTION, get_qdrant_client
from app.ingestion.indexing import build_embedding_input


PAGE_SIZE = 128
SAMPLE_LIMIT = 5


def load_database_snapshot() -> tuple[dict[str, dict], set[str], dict[str, int]]:
    """Load expected child metadata and current embedding-input hashes."""
    parent_chunk = aliased(LegalChunk)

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
            parent_chunk.content.label("parent_heading"),
        )
        .join(
            LegalDocument,
            LegalChunk.document_id == LegalDocument.id,
        )
        .join(parent_chunk, LegalChunk.parent_id == parent_chunk.id)
        .where(
            LegalChunk.parent_id.is_not(None),
            parent_chunk.parent_id.is_(None),
            parent_chunk.document_id == LegalChunk.document_id,
        )
    )

    with Session(engine) as session:
        document_count = session.scalar(
            select(func.count()).select_from(LegalDocument)
        )
        parent_count = session.scalar(
            select(func.count())
            .select_from(LegalChunk)
            .where(LegalChunk.parent_id.is_(None))
        )
        child_ids = {
            str(chunk_id)
            for chunk_id in session.scalars(
                select(LegalChunk.id).where(
                    LegalChunk.parent_id.is_not(None)
                )
            )
        }
        rows = session.execute(statement).all()

    expected: dict[str, dict] = {}

    for row in rows:
        embedding_input = build_embedding_input(row)
        expected[str(row.id)] = {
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
            "embedding_input_sha256": hashlib.sha256(
                embedding_input.encode("utf-8")
            ).hexdigest(),
            "bm25_schema": BM25_SCHEMA,
        }

    counts = {
        "documents": int(document_count or 0),
        "parents": int(parent_count or 0),
        "children": len(child_ids),
        "valid_children": len(expected),
    }
    return expected, child_ids, counts


def read_qdrant_points() -> tuple[dict[str, object], object]:
    """Read collection configuration and all point payloads/vectors."""
    client = get_qdrant_client()

    try:
        collection_info = client.get_collection(QDRANT_COLLECTION)
        points_by_id: dict[str, object] = {}
        duplicate_ids: list[str] = []
        offset = None

        while True:
            points, offset = client.scroll(
                collection_name=QDRANT_COLLECTION,
                limit=PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )

            for point in points:
                point_id = str(point.id)
                if point_id in points_by_id:
                    duplicate_ids.append(point_id)
                points_by_id[point_id] = point

            if offset is None:
                break

        return points_by_id, collection_info, duplicate_ids
    finally:
        client.close()


def validate_collection_config(collection_info: object) -> list[str]:
    """Check dense and BM25 sparse collection configuration."""
    issues: list[str] = []
    params = collection_info.config.params
    dense_config = params.vectors

    if not isinstance(dense_config, models.VectorParams):
        issues.append("Dense vector không dùng cấu hình vector đơn mặc định.")
    else:
        if dense_config.size != EMBEDDING_DIMENSIONS:
            issues.append(
                "Dense vector config sai số chiều: "
                f"{dense_config.size}, cần {EMBEDDING_DIMENSIONS}."
            )
        if dense_config.distance != models.Distance.COSINE:
            issues.append(
                "Dense vector config không dùng khoảng cách cosine."
            )

    sparse_config = params.sparse_vectors or {}
    bm25_config = sparse_config.get(BM25_VECTOR_NAME)
    if bm25_config is None:
        issues.append(f"Collection thiếu sparse vector {BM25_VECTOR_NAME}.")
    elif bm25_config.modifier != models.Modifier.IDF:
        issues.append(f"Sparse vector {BM25_VECTOR_NAME} không dùng IDF.")

    if str(collection_info.status).lower() not in {"green", "status.green"}:
        issues.append(
            f"Collection status không green: {collection_info.status}."
        )

    return issues


def validate_point_vectors(point: object) -> tuple[str | None, str | None]:
    """Return a dense-vector error and a sparse-vector error, if any."""
    vectors = point.vector
    dense = None
    sparse = None

    if isinstance(vectors, dict):
        sparse = vectors.get(BM25_VECTOR_NAME)
        dense_candidates = [
            vector
            for name, vector in vectors.items()
            if name != BM25_VECTOR_NAME
        ]
        if len(dense_candidates) == 1:
            dense = dense_candidates[0]
        elif not dense_candidates:
            return "dense vector missing", None
        else:
            return "unexpected number of dense vectors", None
    elif isinstance(vectors, list):
        dense = vectors

    dense_error = None
    try:
        dense_length = len(dense) if dense is not None else 0
    except TypeError:
        dense_length = 0

    if dense_length == 0:
        dense_error = "dense vector missing"
    elif dense_length != EMBEDDING_DIMENSIONS:
        dense_error = f"dense vector has {dense_length} dimensions"
    else:
        try:
            if not all(math.isfinite(float(value)) for value in dense):
                dense_error = "dense vector contains non-finite values"
        except (TypeError, ValueError):
            dense_error = "dense vector contains invalid values"

    if sparse is None:
        return dense_error, "BM25 sparse vector missing"

    if isinstance(sparse, dict):
        indices = sparse.get("indices")
        values = sparse.get("values")
    else:
        indices = getattr(sparse, "indices", None)
        values = getattr(sparse, "values", None)

    if indices is None or values is None:
        return dense_error, "BM25 sparse vector has no indices or values"
    if len(indices) == 0 or len(indices) != len(values):
        return dense_error, "BM25 sparse vector is empty or malformed"
    if not all(
        isinstance(index, int) and not isinstance(index, bool) and index >= 0
        for index in indices
    ):
        return dense_error, "BM25 sparse vector has invalid indices"
    if len(set(indices)) != len(indices):
        return dense_error, "BM25 sparse vector has duplicate indices"

    try:
        if not all(math.isfinite(float(value)) for value in values):
            return dense_error, "BM25 sparse vector has non-finite values"
    except (TypeError, ValueError):
        return dense_error, "BM25 sparse vector has invalid values"

    return dense_error, None


def main() -> int:
    try:
        expected, database_child_ids, database_counts = load_database_snapshot()
        points_by_id, collection_info, duplicate_ids = read_qdrant_points()
    except Exception as exc:
        print(f"Audit không hoàn tất: {type(exc).__name__}: {exc}")
        return 2

    expected_ids = set(expected)
    qdrant_ids = set(points_by_id)
    missing_ids = sorted(expected_ids - qdrant_ids)
    extra_ids = sorted(qdrant_ids - expected_ids)
    invalid_database_links = sorted(database_child_ids - expected_ids)
    payload_mismatches: Counter[str] = Counter()
    payload_samples: dict[str, list[str]] = {}
    dense_errors: Counter[str] = Counter()
    sparse_errors: Counter[str] = Counter()

    for point_id, point in points_by_id.items():
        dense_error, sparse_error = validate_point_vectors(point)
        if dense_error:
            dense_errors[dense_error] += 1
        if sparse_error:
            sparse_errors[sparse_error] += 1

        expected_payload = expected.get(point_id)
        if expected_payload is None:
            continue

        payload = point.payload or {}
        for field, expected_value in expected_payload.items():
            if payload.get(field) != expected_value:
                payload_mismatches[field] += 1
                samples = payload_samples.setdefault(field, [])
                if len(samples) < SAMPLE_LIMIT:
                    samples.append(point_id)

    config_issues = validate_collection_config(collection_info)
    issues: list[str] = list(config_issues)

    if not expected_ids:
        issues.append("PostgreSQL không có child hợp lệ để audit.")
    if missing_ids:
        issues.append(f"Qdrant thiếu {len(missing_ids)} point.")
    if extra_ids:
        issues.append(f"Qdrant có {len(extra_ids)} point không khớp child PostgreSQL.")
    if invalid_database_links:
        issues.append(
            f"{len(invalid_database_links)} child PostgreSQL có liên kết document/parent không hợp lệ."
        )
    if duplicate_ids:
        issues.append(f"Qdrant scroll trả lặp {len(duplicate_ids)} point ID.")
    if payload_mismatches:
        issues.append("Payload hoặc hash đầu vào embedding không khớp PostgreSQL.")
    if dense_errors:
        issues.append("Có dense vector thiếu, sai chiều hoặc chứa giá trị lỗi.")
    if sparse_errors:
        issues.append("Có BM25 sparse vector thiếu hoặc sai cấu trúc.")

    print(f"PostgreSQL: documents={database_counts['documents']}, "
          f"parents={database_counts['parents']}, "
          f"children={database_counts['children']}, "
          f"valid_children={database_counts['valid_children']}")
    print(f"Qdrant collection: {QDRANT_COLLECTION}")
    print(f"Qdrant: status={collection_info.status}, "
          f"reported_points={collection_info.points_count}, "
          f"points_read={len(points_by_id)}")
    print(f"ID audit: missing={len(missing_ids)}, extra={len(extra_ids)}, "
          f"invalid_database_links={len(invalid_database_links)}, "
          f"duplicate_scroll_ids={len(duplicate_ids)}")
    print("Payload/hash mismatches: "
          f"{dict(payload_mismatches) if payload_mismatches else 'none'}")
    print("Dense vector errors: "
          f"{dict(dense_errors) if dense_errors else 'none'}")
    print("BM25 vector errors: "
          f"{dict(sparse_errors) if sparse_errors else 'none'}")

    for field, samples in payload_samples.items():
        print(f"Payload mismatch samples for {field}: {', '.join(samples)}")
    if missing_ids:
        print("Missing point ID samples: "
              f"{', '.join(missing_ids[:SAMPLE_LIMIT])}")
    if extra_ids:
        print("Extra point ID samples: "
              f"{', '.join(extra_ids[:SAMPLE_LIMIT])}")
    if invalid_database_links:
        print("Invalid database child ID samples: "
              f"{', '.join(invalid_database_links[:SAMPLE_LIMIT])}")

    if issues:
        print("\nAUDIT FAILED")
        for issue in issues:
            print(f"- {issue}")
        return 1

    print("\nAUDIT PASSED: PostgreSQL children and Qdrant points are synchronized.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
