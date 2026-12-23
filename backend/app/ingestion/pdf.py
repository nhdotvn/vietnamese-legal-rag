from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


def extract_pdf_pages(pdf_path: Path) -> list[ExtractedPage]:
    reader = PdfReader(str(pdf_path))
    extracted_pages: list[ExtractedPage] = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text(extraction_mode="layout") or ""
        extracted_pages.append(
            ExtractedPage(
                page_number=page_number,
                text=page_text.strip(),
            )
        )

    return extracted_pages