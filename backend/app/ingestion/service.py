import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import engine
from app.ingestion.chunking import build_child_chunks, extract_articles
from app.ingestion.pdf import extract_pdf_pages
from app.models import LegalChunk, LegalDocument


@dataclass(frozen=True)
class IngestionResult:
    document_id: uuid.UUID
    created: bool
    parent_count: int
    child_count: int


def _get_result(
    session: Session,
    document_id: uuid.UUID,
    created: bool,
) -> IngestionResult:
    parent_count, child_count = session.execute(
        select(
            func.count(LegalChunk.id).filter(
                LegalChunk.parent_id.is_(None)
            ),
            func.count(LegalChunk.id).filter(
                LegalChunk.parent_id.is_not(None)
            ),
        ).where(LegalChunk.document_id == document_id)
    ).one()

    return IngestionResult(
        document_id=document_id,
        created=created,
        parent_count=parent_count,
        child_count=child_count,
    )


def ingest_pdf(
    pdf_path: Path,
    title: str,
    document_number: str | None = None,
    *,
    document_status: str = "ready",
    validity: dict | None = None,
    source_filename: str | None = None,
) -> IngestionResult:
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Không tìm thấy file PDF: {pdf_path}")

    if not title.strip():
        raise ValueError("Tên tài liệu không được để trống.")
    if document_status not in {"indexing", "ready"}:
        raise ValueError("document_status phải là indexing hoặc ready.")

    file_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    # Return the existing result for previously ingested content.
    with Session(engine) as session:
        existing_id = session.scalar(
            select(LegalDocument.id).where(
                LegalDocument.source_sha256 == file_hash
            )
        )
        if existing_id is not None:
            if validity is not None:
                document = session.get(LegalDocument, existing_id)
                if document.ingestion_status != "ready":
                    document.title, document.document_number = title.strip(), document_number
                    for key, value in validity.items():
                        setattr(document, key, value)
                    session.commit()
            return _get_result(session, existing_id, created=False)

    pages = extract_pdf_pages(pdf_path)
    articles, _ = extract_articles(pages)

    if not articles:
        raise ValueError("Không nhận diện được Điều nào trong PDF.")

    article_numbers = [article.article_number for article in articles]

    if len(article_numbers) != len(set(article_numbers)):
        raise ValueError("Có số Điều bị lặp. Hãy kiểm tra lại preview.")

    if article_numbers != sorted(article_numbers):
        raise ValueError("Thứ tự Điều không tăng dần. Hãy kiểm tra preview.")

    prepared_chunks = [
        (article, build_child_chunks(article))
        for article in articles
    ]

    for article, children in prepared_chunks:
        heading = article.lines[0].text
        children_content = "\n".join(
            child.content for child in children
        )

        # Check that the heading and children preserve the complete article.
        candidates = {
            children_content,
            heading + "\n" + children_content,
        }

        if article.content not in candidates:
            raise ValueError(
                f"{article.citation_label}: nội dung parent + children "
                "không khớp Điều gốc. Dừng ingest để tránh mất nội dung."
            )

        # Check each child against the size threshold.
        for child in children:
            if child.needs_further_split:
                raise ValueError(
                    f"{child.citation_label} còn dài, cần chia tiếp."
                )
    # Use one transaction for the document and its chunks.
    with Session(engine) as session:
        with session.begin():
            document = LegalDocument(
                title=title.strip(),
                document_number=document_number, **(validity or {}),
                source_filename=source_filename or pdf_path.name,
                source_sha256=file_hash,
                ingestion_status=document_status,
            )
            session.add(document)
            session.flush()

            sequence = 0

            for article, children in prepared_chunks:
                sequence += 1

                parent = LegalChunk(
                    document_id=document.id,
                    parent_id=None,
                    sequence=sequence,
                    citation_label=article.citation_label,
                    page_start=article.page_start,
                    page_end=article.page_end,
                    content=article.lines[0].text,
                )
                session.add(parent)
                session.flush()

                for child in children:
                    sequence += 1

                    session.add(
                        LegalChunk(
                            document_id=document.id,
                            parent_id=parent.id,
                            sequence=sequence,
                            citation_label=child.citation_label,
                            page_start=child.page_start,
                            page_end=child.page_end,
                            content=child.content,
                        )
                    )

            session.flush()
            result = _get_result(
                session, document.id, created=True
            )

        return result
