from pathlib import Path

from app.ingestion.pdf import extract_pdf_pages


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def inspect_pdf(pdf_path: Path) -> None:
    pages = extract_pdf_pages(pdf_path)
    low_text_pages: list[int] = []
    total_characters = 0
    first_page_sample = ""

    for page in pages:
        total_characters += len(page.text)

        if len(page.text) < 30:
            low_text_pages.append(page.page_number)

        if page.page_number == 1:
            first_page_sample = page.text[:300]

    print(f"\nFile: {pdf_path.relative_to(RAW_DIR)}")
    print(f"Pages: {len(pages)}")
    print(f"Total extracted characters: {total_characters}")
    print(f"Pages with fewer than 30 characters: {low_text_pages}")
    print(f"First-page sample:\n{first_page_sample}")


def main() -> None:
    pdf_files = sorted(
        path
        for path in RAW_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        print(f"No PDF files found under: {RAW_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF file(s).")

    for pdf_path in pdf_files:
        try:
            inspect_pdf(pdf_path)
        except Exception as error:
            print(
                f"\nFailed to inspect {pdf_path.relative_to(RAW_DIR)}: "
                f"{type(error).__name__}: {error}"
            )


if __name__ == "__main__":
    main()