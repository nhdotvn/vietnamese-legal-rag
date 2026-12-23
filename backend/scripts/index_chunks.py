import argparse

from app.embedding import EMBEDDING_MODEL
from app.ingestion.indexing import index_chunks
from app.vector_store import QDRANT_COLLECTION, get_qdrant_client


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tạo embedding và index child chunks vào Qdrant."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn số child để chạy thử.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit phải lớn hơn 0.")

    print(f"Model: {EMBEDDING_MODEL}")
    print(f"Collection: {QDRANT_COLLECTION}")
    result = index_chunks(
        limit=args.limit,
        on_progress=lambda processed, total: print(
            f"Đã xử lý {processed}/{total}", flush=True
        ),
    )
    client = get_qdrant_client()
    try:
        count = client.count(
            collection_name=QDRANT_COLLECTION,
            exact=True,
        ).count
    finally:
        client.close()

    print("\nIndexing hoàn tất.")
    print(f"Số child đã ghi trong lần chạy: {result.indexed}")
    print(f"Số child đã có và không đổi: {result.skipped}")
    print(f"Tổng point trong collection: {count}")


if __name__ == "__main__":
    main()
