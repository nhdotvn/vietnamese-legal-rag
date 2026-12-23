
import re
from dataclasses import dataclass

from app.ingestion.pdf import ExtractedPage

ARTICLE_HEADING_RE = re.compile(
    r"^\s*Điều\s+(\d+)\.\s+(.+)$",
    re.IGNORECASE,
)
CLAUSE_START_RE = re.compile(r"^\s*(\d{1,3})\.\s*")
POINT_START_RE = re.compile(r"^\s*([a-zđ])\)\s*", re.IGNORECASE)

GAZETTE_HEADER_RE = re.compile(
    r"^(?:\d+\s+)?CÔNG\s+BÁO\s*/\s*Số\b",
    re.IGNORECASE,
)

STRUCTURE_HEADING_RE = re.compile(
    r"^(?:"
    r"Chương\s+[IVXLCDM]+"
    r"|Mục\s+\d+"
    r"|Phần\s+thứ\s+(?:nhất|hai|ba|tư|bốn|năm|sáu)"
    r")\s*$",
    re.IGNORECASE,
)
# Preview threshold for passages that may need splitting.
MAX_CHILD_CHARS = 3000


@dataclass(frozen=True)
class SourceLine:
    page_number: int
    text: str


@dataclass(frozen=True)
class ArticleDraft:
    article_number: int
    citation_label: str
    lines: tuple[SourceLine, ...]

    @property
    def content(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def page_start(self) -> int:
        return self.lines[0].page_number

    @property
    def page_end(self) -> int:
        return self.lines[-1].page_number


@dataclass(frozen=True)
class ChildDraft:
    parent_article_number: int
    citation_label: str
    page_start: int
    page_end: int
    content: str
    needs_further_split: bool

def clean_source_lines(
    pages: list[ExtractedPage],
) -> tuple[list[SourceLine], list[SourceLine]]:
    """Keep source lines and record removed Official Gazette headers."""
    kept_lines: list[SourceLine] = []
    removed_lines: list[SourceLine] = []

    for page in pages:
        nonempty_lines = [
            line.strip()
            for line in page.text.splitlines()
            if line.strip()
        ]

        for index, text in enumerate(nonempty_lines):
            source_line = SourceLine(
                page_number=page.page_number,
                text=text,
            )

            # Detect Gazette headers only near the top of a page.
            if index < 3 and GAZETTE_HEADER_RE.match(text):
                removed_lines.append(source_line)
                continue

            kept_lines.append(source_line)

    return kept_lines, removed_lines


def is_structure_heading(
    lines: list[SourceLine],
    index: int,
) -> bool:
    """Match a part, chapter or section followed by an uppercase title."""
    if not STRUCTURE_HEADING_RE.fullmatch(lines[index].text):
        return False

    if index + 1 >= len(lines):
        return False

    return lines[index + 1].text.isupper()

def extract_articles(
    pages: list[ExtractedPage],
) -> tuple[list[ArticleDraft], list[str]]:
    articles: list[ArticleDraft] = []

    # Include preambles and headings outside articles.
    outside_article_lines: list[str] = []

    source_lines, _ = clean_source_lines(pages)

    current_number: int | None = None
    current_lines: list[SourceLine] = []

    def save_current_article() -> None:
        if current_number is None or not current_lines:
            return

        articles.append(
            ArticleDraft(
                article_number=current_number,
                citation_label=f"Điều {current_number}",
                lines=tuple(current_lines),
            )
        )

    for index, source_line in enumerate(source_lines):
        heading_match = ARTICLE_HEADING_RE.match(source_line.text)

        if heading_match:
            save_current_article()

            current_number = int(heading_match.group(1))
            current_lines = [source_line]
            continue

        if is_structure_heading(source_lines, index):
            # End the current article before a new part, chapter or section.
            save_current_article()

            current_number = None
            current_lines = []
            outside_article_lines.append(source_line.text)
            continue

        if current_number is None:
            outside_article_lines.append(source_line.text)
        else:
            current_lines.append(source_line)

    save_current_article()

    return articles, outside_article_lines

def _group_by_marker(
    lines: list[SourceLine],
    marker_pattern: re.Pattern[str],
) -> list[tuple[str, list[SourceLine]]]:
    groups: list[tuple[str, list[SourceLine]]] = []
    prefix_lines: list[SourceLine] = []
    current_lines: list[SourceLine] = []
    current_label: str | None = None

    for line in lines:
        match = marker_pattern.match(line.text)

        if match:
            if current_lines:
                if current_label is None:
                    prefix_lines.extend(current_lines)
                else:
                    groups.append((current_label, current_lines))

            current_lines = [line]
            current_label = match.group(1)
        else:
            current_lines.append(line)

    if current_lines:
        if current_label is None:
            prefix_lines.extend(current_lines)
        else:
            groups.append((current_label, current_lines))

    if prefix_lines and groups:
        first_label, first_lines = groups[0]
        groups[0] = (first_label, prefix_lines + first_lines)

    return groups


def _make_child(
    article: ArticleDraft,
    label: str,
    lines: list[SourceLine],
    max_chars: int,
) -> ChildDraft:
    content = "\n".join(line.text for line in lines)

    return ChildDraft(
        parent_article_number=article.article_number,
        citation_label=label,
        page_start=min(line.page_number for line in lines),
        page_end=max(line.page_number for line in lines),
        content=content,
        needs_further_split=len(content) > max_chars,
    )


def build_child_chunks(
    article: ArticleDraft,
    max_chars: int = MAX_CHILD_CHARS,
) -> list[ChildDraft]:
    # Skip the article heading when splitting clauses.
    body_lines = list(article.lines[1:])
    clause_groups = _group_by_marker(body_lines, CLAUSE_START_RE)

    # Keep an article without clauses as a single child.
    if not clause_groups:
        return [
            _make_child(
                article,
                article.citation_label,
                list(article.lines),
                max_chars,
            )
        ]

    children: list[ChildDraft] = []

    for clause_number, clause_lines in clause_groups:
        clause_label = f"{article.citation_label}, Khoản {clause_number}"
        clause_content = "\n".join(line.text for line in clause_lines)

        if len(clause_content) <= max_chars:
            children.append(
                _make_child(article, clause_label, clause_lines, max_chars)
            )
            continue

        # Try splitting long clauses into lettered points.
        point_groups = _group_by_marker(clause_lines, POINT_START_RE)

        if not point_groups:
            children.append(
                _make_child(article, clause_label, clause_lines, max_chars)
            )
            continue

        for point_letter, point_lines in point_groups:
            point_label = (
                f"{clause_label}, Điểm {point_letter.lower()}"
            )
            children.append(
                _make_child(article, point_label, point_lines, max_chars)
            )

    return children