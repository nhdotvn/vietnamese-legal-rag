
from pathlib import Path

from app.ingestion.chunking import (
    build_child_chunks,
    clean_source_lines,
    extract_articles,
)
from app.ingestion.pdf import extract_pdf_pages


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def main() -> None:
    pdf_files = sorted(RAW_DIR.rglob("*.pdf"))

    if not pdf_files:
        raise RuntimeError(f"Không có PDF trong {RAW_DIR}")

    for pdf_path in pdf_files:
        pages = extract_pdf_pages(pdf_path)
        _, removed_lines = clean_source_lines(pages)
        articles, outside_lines = extract_articles(pages)

        numbers = [article.article_number for article in articles]

        if not articles:
            raise RuntimeError(f"{pdf_path.name}: không tìm thấy Điều.")

        if len(numbers) != len(set(numbers)):
            raise RuntimeError(f"{pdf_path.name}: có số Điều bị lặp.")

        if numbers != sorted(numbers):
            raise RuntimeError(f"{pdf_path.name}: thứ tự Điều không đúng.")

        children = []

        for article in articles:
            article_children = build_child_chunks(article)
            children.extend(article_children)

            joined = "\n".join(
                child.content for child in article_children
            )

            candidates = {
                joined,
                article.lines[0].text + "\n" + joined,
            }

            if article.content not in candidates:
                raise RuntimeError(
                    f"{pdf_path.name}, {article.citation_label}: "
                    "children không giữ đủ nội dung Điều sau làm sạch."
                )

        long_children = [
            child.citation_label
            for child in children
            if child.needs_further_split
        ]

        remaining_headers = [
            child.citation_label
            for child in children
            if "CÔNG BÁO" in child.content
        ]

        print("\n" + "=" * 70)
        print(f"File: {pdf_path.name}")
        print(f"Số Điều: {len(articles)}")
        print(f"Số child: {len(children)}")
        print(f"Dòng Công báo đã loại: {len(removed_lines)}")
        print(f"Số dòng ngoài Điều: {len(outside_lines)}")
        print(f"Child còn dòng Công báo: {remaining_headers}")
        print(f"Child cần chia tiếp: {long_children}")
        print("Kiểm tra bảo toàn nội dung sau làm sạch: OK")

        print("\nMột số dòng đã loại:")
        for line in removed_lines[:3]:
            print(f"Trang {line.page_number}: {line.text}")

        if pdf_path.name == "1_Luat_Dat_Dai.pdf":
            article_25 = next(
                article
                for article in articles
                if article.article_number == 25
            )

            print("\nChild cuối của Điều 25:")
            print(build_child_chunks(article_25)[-1].content)


if __name__ == "__main__":
    main()