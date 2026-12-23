import atexit
import os
from pathlib import Path
from threading import Lock

import httpx

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from app.bm25 import BM25_VECTOR_NAME
from app.embedding import EMBEDDING_DIMENSIONS
from app.observability import event, remaining_timeout


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "legal_children_te3small_v1",
)


def get_qdrant_client(*, timeout: float = 15) -> QdrantClient:
    return QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.getenv("QDRANT_API_KEY"),
        timeout=remaining_timeout(timeout),
        cloud_inference=True,
    )


# Only retrieval borrows this process-wide client. Indexing and health probes
# own their clients and may close them independently.
_search_lock = Lock()
_search_client: QdrantClient | None = None
_has_bm25 = False


def _request_deadline(request: httpx.Request) -> None:
    # Qdrant rounds constructor timeouts to whole seconds. Apply the current
    # caller's fractional budget to this request without mutating the pool.
    request.extensions["timeout"] = httpx.Timeout(remaining_timeout(15)).as_dict()


def search_client(*, sparse: bool = False) -> QdrantClient:
    global _search_client, _has_bm25
    if not _search_lock.acquire(timeout=remaining_timeout(15)):
        raise TimeoutError("turn_deadline_exceeded")
    try:
        if _search_client is None:
            client = QdrantClient(
                url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY"),
                cloud_inference=True, check_compatibility=False, timeout=15,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=8, keepalive_expiry=60),
                event_hooks={"request": [_request_deadline]},
            )
            try:
                info = client.get_collection(QDRANT_COLLECTION)
                _has_bm25 = BM25_VECTOR_NAME in (info.config.params.sparse_vectors or {})
            except Exception:
                client.close()
                raise
            _search_client = client
        if sparse and not _has_bm25:
            raise RuntimeError("Hãy chạy scripts.index_bm25 trước.")
        return _search_client
    finally:
        _search_lock.release()


@atexit.register
def close_search_client() -> None:
    global _search_client
    with _search_lock:
        if _search_client is not None:
            _search_client.close()
            _search_client = None


# Qdrant Cloud rejects filters on unindexed fields (strict mode is on by default).
FILTERED_FIELDS = {
    "document_id": models.PayloadSchemaType.KEYWORD,
    "embedding_model": models.PayloadSchemaType.KEYWORD,
    "embedding_dimensions": models.PayloadSchemaType.INTEGER,
    "bm25_schema": models.PayloadSchemaType.KEYWORD,
}


def ensure_payload_indexes(client: QdrantClient) -> None:
    existing = client.get_collection(QDRANT_COLLECTION).payload_schema or {}
    for field, schema in FILTERED_FIELDS.items():
        if field not in existing:
            client.create_payload_index(QDRANT_COLLECTION, field, field_schema=schema, wait=True)


def ensure_collection(client: QdrantClient) -> None:
    if not client.collection_exists(QDRANT_COLLECTION):
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIMENSIONS,
                distance=models.Distance.COSINE,
            ),
            sparse_vectors_config={
                BM25_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        ensure_payload_indexes(client)
        event("index.created", index_version=QDRANT_COLLECTION)
        return

    info = client.get_collection(QDRANT_COLLECTION)
    vectors = info.config.params.vectors

    if not isinstance(vectors, models.VectorParams):
        raise RuntimeError(
            "Collection không dùng dense vector mặc định."
        )

    if (
        vectors.size != EMBEDDING_DIMENSIONS
        or vectors.distance != models.Distance.COSINE
    ):
        raise RuntimeError("Cấu hình dense vector không phù hợp.")

    sparse_vectors = info.config.params.sparse_vectors or {}

    if BM25_VECTOR_NAME not in sparse_vectors:
        client.create_vector_name(
            collection_name=QDRANT_COLLECTION,
            vector_name=BM25_VECTOR_NAME,
            vector_name_config=models.SparseVectorNameConfig(
                sparse=models.SparseVectorConfig(
                    modifier=models.Modifier.IDF,
                )
            ),
            wait=True,
        )
        print("Đã bổ sung cấu hình sparse vector BM25.")

    elif (
        sparse_vectors[BM25_VECTOR_NAME].modifier
        != models.Modifier.IDF
    ):
        raise RuntimeError("Sparse vector BM25 cần modifier IDF.")

    ensure_payload_indexes(client)
