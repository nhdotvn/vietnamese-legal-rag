import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import engine
from app.models import LegalChunk


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chuyển parent từ toàn Điều sang dòng tiêu đề."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Ghi thay đổi vào database. Mặc định chỉ kiểm tra.",
    )
    args = parser.parse_args()

    with Session(engine) as session:
        with session.begin():
            chunks = session.scalars(
                select(LegalChunk).order_by(
                    LegalChunk.document_id,
                    LegalChunk.sequence,
                    LegalChunk.id,
                )
            ).all()

            parents = [
                chunk for chunk in chunks
                if chunk.parent_id is None
            ]

            children_by_parent = {}

            for chunk in chunks:
                if chunk.parent_id is not None:
                    children_by_parent.setdefault(
                        chunk.parent_id, []
                    ).append(chunk)

            updates = []
            saved_characters = 0

            # Validate all parents before modifying any of them.
            for parent in parents:
                children = children_by_parent.get(parent.id, [])

                if not children:
                    raise RuntimeError(
                        f"Parent {parent.id} không có child. Dừng chuyển đổi."
                    )

                if not parent.content:
                    raise RuntimeError(
                        f"Parent {parent.id} có content rỗng."
                    )

                heading = parent.content.splitlines()[0]

                # Single-line parents are already compact.
                if parent.content == heading:
                    continue

                children_content = "\n".join(
                    child.content for child in children
                )

                candidates = {
                    children_content,
                    heading + "\n" + children_content,
                }

                if parent.content not in candidates:
                    raise RuntimeError(
                        f"{parent.citation_label}, ID {parent.id}: "
                        "children chưa giữ đủ nội dung Điều gốc. "
                        "Database chưa được thay đổi."
                    )

                updates.append((parent, heading))
                saved_characters += len(parent.content) - len(heading)

            print(f"Số parent kiểm tra: {len(parents)}")
            print(f"Số parent cần rút gọn: {len(updates)}")
            print(f"Số ký tự loại khỏi parent: {saved_characters:,}")

            if not args.apply:
                print("Chỉ kiểm tra. Database chưa được thay đổi.")
                return

            if not updates:
                print("Không có parent cần chuyển đổi.")
                return

            # Back up the original text before updating.
            backup_dir = PROJECT_ROOT / "data" / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now(timezone.utc).strftime(
                "%Y%m%dT%H%M%S%fZ"
            )
            backup_path = (
                backup_dir / f"parent_contents_{timestamp}.json"
            )

            backup = [
                {
                    "parent_id": str(parent.id),
                    "document_id": str(parent.document_id),
                    "citation_label": parent.citation_label,
                    "content": parent.content,
                }
                for parent, _ in updates
            ]

            with backup_path.open("x", encoding="utf-8") as file:
                json.dump(
                    backup,
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

            print(f"Backup: {backup_path}")

            for parent, heading in updates:
                parent.content = heading

        print("Đã chuyển parent sang metadata thành công.")


if __name__ == "__main__":
    main()