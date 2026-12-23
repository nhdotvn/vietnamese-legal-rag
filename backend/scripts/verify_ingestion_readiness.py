"""Verify that only ready documents can enter a grounded evidence context."""

from uuid import uuid4

from sqlalchemy.orm import Session

from app.database import engine
from app.evidence import build_evidence_context
from app.models import LegalChunk, LegalDocument


def main() -> None:
    document_id = uuid4()
    document_number = f"READINESS-{document_id}"
    document_title = "Bộ luật kiểm tra trạng thái ingest"
    parent_id = uuid4()
    child_id = uuid4()
    document = LegalDocument(
        id=document_id,
        title=document_title,
        document_number=document_number,
        source_filename="readiness-fixture.pdf",
        source_sha256=document_id.hex,
        ingestion_status="indexing",
    )

    try:
        with Session(engine) as session, session.begin():
            session.add(document)
            session.flush()
            session.add(
                LegalChunk(
                    id=parent_id,
                    document_id=document_id,
                    parent_id=None,
                    sequence=1,
                    citation_label="Điều 987654",
                    content="Điều 987654. Điều khoản kiểm tra trạng thái ingest.",
                )
            )
            session.flush()
            session.add(
                LegalChunk(
                    id=child_id,
                    document_id=document_id,
                    parent_id=parent_id,
                    sequence=2,
                    citation_label="Điều 987654, Khoản 1",
                    content="Khoản 1. Nội dung chỉ được dùng khi tài liệu sẵn sàng.",
                )
            )

        question = (
            f"Điều 987654 của {document_title} {document_number} quy định gì?"
        )
        hidden = build_evidence_context(question, [])
        if hidden.status != "article_not_found" or hidden.items:
            raise AssertionError("Tài liệu đang index lọt vào evidence context.")

        with Session(engine) as session, session.begin():
            stored_document = session.get(LegalDocument, document_id)
            stored_document.ingestion_status = "ready"

        ready = build_evidence_context(question, [])
        if ready.status != "ready" or [item.chunk_id for item in ready.items] != [child_id]:
            raise AssertionError("Tài liệu ready không được nạp vào evidence context.")

        print("PASS indexing document is excluded from evidence")
        print("PASS ready document is available in evidence")
    finally:
        with Session(engine) as session, session.begin():
            stored_document = session.get(LegalDocument, document_id)
            if stored_document is not None:
                session.delete(stored_document)


if __name__ == "__main__":
    main()
