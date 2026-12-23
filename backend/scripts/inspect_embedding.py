from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import engine
from app.embedding import EMBEDDING_MODEL, embed_texts
from app.models import LegalChunk, LegalDocument


def main() -> None:
    statement = (
        select(
            LegalChunk,
            LegalDocument.title,
            LegalDocument.document_number,
        )
        .join(
            LegalDocument,
            LegalChunk.document_id == LegalDocument.id,
        )
        .where(LegalChunk.parent_id.is_not(None))
        .order_by(
            LegalDocument.title,
            LegalChunk.sequence,
            LegalChunk.id,
        )
        .limit(1)
    )

    with Session(engine) as session:
        row = session.execute(statement).first()

        if row is None:
            raise RuntimeError(
                "Database chưa có child chunk. "
                "Hãy ingest PDF trước khi chạy script này."
            )

        chunk, title, document_number = row

        # Read required fields before closing the session.
        chunk_id = str(chunk.id)
        citation_label = chunk.citation_label or "Chưa có nhãn"
        content = chunk.content

    document_label = title
    if document_number:
        document_label += f" ({document_number})"

    embedding_input = (
        f"Văn bản: {document_label}\n"
        f"Vị trí: {citation_label}\n"
        f"Nội dung:\n{content}"
    )

    print(f"Model: {EMBEDDING_MODEL}")
    print(f"Child ID: {chunk_id}")
    print(f"Văn bản: {document_label}")
    print(f"Vị trí: {citation_label}")
    print(f"Số ký tự đầu vào: {len(embedding_input)}")
    print("Đang tạo embedding...")

    vector = embed_texts([embedding_input])[0]

    print("Tạo embedding thành công.")
    print(f"Số chiều: {len(vector)}")
    print(f"5 giá trị đầu: {vector[:5]}")


if __name__ == "__main__":
    main()