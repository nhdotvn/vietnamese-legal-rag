"""Copy dense vectors into a new collection, rebuild sparse vectors, then audit."""
import argparse
from contextlib import closing

from qdrant_client.models import PointStruct

from app.vector_store import QDRANT_COLLECTION, ensure_collection, get_qdrant_client
from scripts import audit_index_sync, index_bm25


def rebuild(source: str) -> None:
    with closing(get_qdrant_client()) as client:
        if source == QDRANT_COLLECTION or client.collection_exists(QDRANT_COLLECTION):
            raise ValueError("Select a new, unused destination collection")
        if not client.collection_exists(source):
            raise ValueError("Missing source collection")
        ensure_collection(client)
        offset = None
        while True:
            batch, offset = client.scroll(source, limit=64, offset=offset, with_vectors=[""], with_payload=True)
            points = []
            for point in batch:
                dense = point.vector[""] if isinstance(point.vector, dict) else point.vector
                payload = dict(point.payload or {})
                payload.pop("bm25_schema", None)
                points.append(PointStruct(id=point.id, vector=dense, payload=payload))
            if points:
                client.upsert(QDRANT_COLLECTION, points=points, wait=True)
            if offset is None:
                break
    index_bm25.main()
    if audit_index_sync.main():
        raise RuntimeError("Audit failed. Keep traffic on the previous collection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    rebuild(parser.parse_args().source)
