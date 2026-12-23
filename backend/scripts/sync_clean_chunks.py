
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import engine
from app.ingestion.chunking import build_child_chunks, extract_articles
from app.ingestion.pdf import extract_pdf_pages
from app.models import LegalChunk, LegalDocument


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = (PROJECT_ROOT / "data" / "raw").resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đồng bộ chunk đã làm sạch, giữ nguyên UUID."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Ghi thay đổi. Mặc định chỉ kiểm tra.",
    )
    args = parser.parse_args()

    updates = []
    backup_records = []

    def prepare_update(chunk, content, page_start, page_end):
        new_values = {
            "content": content,
            "page_start": page_start,
            "page_end": page_end,
        }

        old_values = {
            field: getattr(chunk, field)
            for field in new_values
        }

        if old_values == new_values:
            return

        updates.append((chunk, new_values))
        backup_records.append({
            "chunk_id": str(chunk.id),
            "document_id": str(chunk.document_id),
            "citation_label": chunk.citation_label,
            "before": old_values,
            "after": new_values,
        })

    with Session(engine) as session:
        with session.begin():
            documents = session.scalars(
                select(LegalDocument).order_by(LegalDocument.title)
            ).all()

            if not documents:
                raise RuntimeError("Database chưa có tài liệu.")

            for document in documents:
                pdf_path = (
                    RAW_DIR / document.source_filename
                ).resolve()

                if (
                    not pdf_path.is_relative_to(RAW_DIR)
                    or not pdf_path.is_file()
                ):
                    raise RuntimeError(
                        f"Không tìm thấy PDF hợp lệ: "
                        f"{document.source_filename}"
                    )

                file_hash = hashlib.sha256(
                    pdf_path.read_bytes()
                ).hexdigest()

                if file_hash != document.source_sha256:
                    raise RuntimeError(
                        f"{pdf_path.name}: PDF không khớp file đã ingest."
                    )

                articles, _ = extract_articles(
                    extract_pdf_pages(pdf_path)
                )

                chunks = session.scalars(
                    select(LegalChunk)
                    .where(LegalChunk.document_id == document.id)
                    .order_by(LegalChunk.sequence, LegalChunk.id)
                ).all()

                parents = [
                    chunk for chunk in chunks
                    if chunk.parent_id is None
                ]
                parent_map = {
                    parent.citation_label: parent
                    for parent in parents
                }

                article_labels = [
                    article.citation_label for article in articles
                ]

                if (
                    len(parent_map) != len(parents)
                    or len(set(article_labels)) != len(article_labels)
                    or set(parent_map) != set(article_labels)
                ):
                    raise RuntimeError(
                        f"{pdf_path.name}: danh sách Điều không khớp."
                    )

                visited_children = set()
                updates_before = len(updates)

                for article in articles:
                    parent = parent_map[article.citation_label]

                    stored_children = [
                        chunk for chunk in chunks
                        if chunk.parent_id == parent.id
                    ]
                    stored_map = {
                        child.citation_label: child
                        for child in stored_children
                    }

                    new_children = build_child_chunks(article)
                    new_labels = [
                        child.citation_label for child in new_children
                    ]

                    if (
                        len(stored_map) != len(stored_children)
                        or len(set(new_labels)) != len(new_labels)
                        or set(stored_map) != set(new_labels)
                    ):
                        raise RuntimeError(
                            f"{pdf_path.name}, {article.citation_label}: "
                            "danh sách child không khớp. Dừng đồng bộ."
                        )

                    joined = "\n".join(
                        child.content for child in new_children
                    )

                    if article.content not in {
                        joined,
                        article.lines[0].text + "\n" + joined,
                    }:
                        raise RuntimeError(
                            f"{article.citation_label}: "
                            "children không giữ đủ nội dung."
                        )

                    if any(
                        child.needs_further_split
                        for child in new_children
                    ):
                        raise RuntimeError(
                            f"{article.citation_label}: còn child quá dài."
                        )

                    prepare_update(
                        parent,
                        article.lines[0].text,
                        article.page_start,
                        article.page_end,
                    )

                    for child in new_children:
                        stored = stored_map[child.citation_label]
                        visited_children.add(stored.id)

                        prepare_update(
                            stored,
                            child.content,
                            child.page_start,
                            child.page_end,
                        )

                expected_children = {
                    chunk.id for chunk in chunks
                    if chunk.parent_id is not None
                }

                if visited_children != expected_children:
                    raise RuntimeError(
                        f"{pdf_path.name}: có child chưa được đối chiếu."
                    )

                print(
                    f"{pdf_path.name}: "
                    f"{len(updates) - updates_before} chunk cần cập nhật",
                    flush=True,
                )

            print(f"Tổng chunk cần cập nhật: {len(updates)}")

            if not args.apply:
                print("Chỉ kiểm tra. Database chưa được thay đổi.")
                return

            if not updates:
                print("Dữ liệu đã đồng bộ, không cần cập nhật.")
                return

            backup_dir = PROJECT_ROOT / "data" / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now(timezone.utc).strftime(
                "%Y%m%dT%H%M%S%fZ"
            )
            backup_path = (
                backup_dir / f"clean_chunks_{timestamp}.json"
            )

            with backup_path.open("x", encoding="utf-8") as file:
                json.dump(
                    backup_records,
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

            print(f"Backup: {backup_path}")

            for chunk, values in updates:
                for field, value in values.items():
                    setattr(chunk, field, value)

        print("Đồng bộ PostgreSQL thành công. UUID được giữ nguyên.")


if __name__ == "__main__":
    main()