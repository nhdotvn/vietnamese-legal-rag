from pathlib import Path

from collections import Counter

from app.ingestion.chunking import build_child_chunks, extract_articles
from app.ingestion.pdf import extract_pdf_pages


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

SAMPLE_LIMIT = 5
TEXT_PREVIEW_LENGTH = 220


def shorten(text: str, limit: int = TEXT_PREVIEW_LENGTH) -> str:
    normalized = " ".join(text.split())

    if len(normalized) <= limit:
        return normalized

    return normalized[:limit] + "..."


def inspect_pdf(pdf_path: Path) -> None:
    pages = extract_pdf_pages(pdf_path)
    articles, preamble_lines = extract_articles(pages)
    counts = Counter(article.article_number for article in articles)
    duplicates = {
        number: count
        for number, count in sorted(counts.items())
        if count > 1
    }

    print(f"\n\nSố Điều duy nhất: {len(counts)}")
    print(f"Số Điều bị lặp: {duplicates}")

    if duplicates:
        print("Các lần nhận diện Điều bị lặp:")
        for article in articles:
            if counts[article.article_number] > 1:
                print(
                    f"  {article.citation_label}, "
                    f"trang {article.page_start}-{article.page_end}: "
                    f"{shorten(article.content, 140)}"
                )

    if counts:
        max_number = max(counts)
        missing = sorted(set(range(1, max_number + 1)) - set(counts))
        print(f"Số Điều bị khuyết trong khoảng 1-{max_number}: {missing}")


    children = [
        child
        for article in articles
        for child in build_child_chunks(article)
    ]
    long_children = [
        child for child in children if child.needs_further_split
    ]

    print(f"\nFile: {pdf_path.relative_to(RAW_DIR)}")
    print(f"Số trang: {len(pages)}")
    print(f"Số dòng ngoài Điều: {len(preamble_lines)}")
    print(f"Số Điều nhận diện: {len(articles)}")
    print(f"Số child tạo được: {len(children)}")
    print(f"Child cần xem xét chia tiếp: {len(long_children)}")

    if articles:
        first_article = articles[0]
        last_article = articles[-1]

        print(
            f"Điều đầu: {first_article.citation_label}, "
            f"trang {first_article.page_start}-{first_article.page_end}"
        )
        print(
            f"Điều cuối: {last_article.citation_label}, "
            f"trang {last_article.page_start}-{last_article.page_end}"
        )
        print(f"Metadata parent đầu tiên: {first_article.lines[0].text}")

    print("\nMột số child mẫu:")
    for child in children[:SAMPLE_LIMIT]:
        print(
            f"- {child.citation_label} | "
            f"trang {child.page_start}-{child.page_end} | "
            f"{len(child.content)} ký tự | "
            f"cần chia tiếp: {child.needs_further_split}"
        )
        print(f"  Nội dung: {shorten(child.content)}")

    if long_children:
        print("\nCác child cần xem xét chia tiếp:")
        for child in long_children[:SAMPLE_LIMIT]:
            print(
                f"- {child.citation_label} | "
                f"{len(child.content)} ký tự"
            )


def main() -> None:
    pdf_files = sorted(
        path
        for path in RAW_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        print(f"Không tìm thấy PDF trong: {RAW_DIR}")
        return

    print(f"Tìm thấy {len(pdf_files)} PDF.")

    for pdf_path in pdf_files:
        try:
            inspect_pdf(pdf_path)
        except Exception as error:
            print(
                f"\nLỗi khi đọc {pdf_path.relative_to(RAW_DIR)}: "
                f"{type(error).__name__}: {error}"
            )


if __name__ == "__main__":
    main()
