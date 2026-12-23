import argparse
from pathlib import Path

from app.ingestion.service import ingest_pdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest một PDF luật vào PostgreSQL."
    )
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--number", default=None)

    args = parser.parse_args()

    try:
        result = ingest_pdf(
            pdf_path=args.file.resolve(),
            title=args.title,
            document_number=args.number,
        )
    except Exception as error:
        parser.exit(
            status=1,
            message=f"Ingest thất bại: {type(error).__name__}: {error}\n",
        )

    status = "Đã ingest" if result.created else "File đã tồn tại"

    print(f"Trạng thái: {status}")
    print(f"Document ID: {result.document_id}")
    print(f"Parent đã lưu: {result.parent_count}")
    print(f"Child đã lưu: {result.child_count}")


if __name__ == "__main__":
    main()