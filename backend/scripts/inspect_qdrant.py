from app.vector_store import get_qdrant_client


def main() -> None:
    client = get_qdrant_client()

    try:
        response = client.get_collections()

        print("Kết nối Qdrant thành công.")
        print(f"Số collection: {len(response.collections)}")

        for collection in response.collections:
            print(f"- {collection.name}")
    finally:
        client.close()


if __name__ == "__main__":
    main()