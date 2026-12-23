"""Build bounded, database-grounded evidence contexts from retrieval hits."""

from __future__ import annotations

import re
import json
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from app.validity import application_date, eligible_documents, Validity
from typing import Any, Literal, Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, aliased
from app.observability import event, traced

DEFAULT_EVIDENCE_BUDGET = 12_000
ISSUE_EVIDENCE_BUDGET = 6_000  # UTF-8 bytes bound tokens for byte-level tokenizers.
PROTECTED_RETRIEVAL_RANKS = 3  # Leaving out one of these hits means the issue cannot be answered.
_ARTICLE_REFERENCE_RE = re.compile(r"\bdieu\s+(\d+)\b", re.IGNORECASE)
_ARTICLE_LABEL_RE = re.compile(r"^\s*dieu\s+(\d+)\b", re.IGNORECASE)
_LAST_ARTICLE_RE = re.compile(
    r"\bdieu\s+(?:cuoi(?:\s+cung)?|sau\s+cung|chot)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b\d{4}\b")
_LAW_WORD_RE = re.compile(r"\b(?:bo\s+luat|luat)\b", re.IGNORECASE)
_GENERIC_LAW_REFERENCE_RE = re.compile(
    r"\b(?:bo\s+)?luat\s+(?:nay|do|tren|noi\s+tren)\b",
    re.IGNORECASE,
)


class RetrievalHit(Protocol):
    chunk_id: UUID
    score: float
    document_title: str
    document_number: str | None
    source_filename: str
    child_label: str | None
    child_content: str
    page_start: int | None
    page_end: int | None
    parent_id: UUID
    parent_label: str | None
    parent_heading: str


@dataclass(frozen=True)
class ArticleResolution:
    article_number: int | None
    status: Literal["found", "not_found", "ambiguous"]
    document_titles: tuple[str, ...] = ()
    requested_kind: Literal["number", "last"] = "number"


@dataclass(frozen=True)
class EvidenceItem:
    chunk_id: UUID
    parent_id: UUID
    document_id: UUID
    document_title: str
    document_number: str | None
    source_filename: str
    article_label: str | None
    article_heading: str
    child_label: str | None
    page_start: int | None
    page_end: int | None
    text: str
    score: float | None
    score_kind: str | None
    retrieval_rank: int | None
    origin: Literal[
        "retrieval",
        "requested_article_context",
        "sibling_article_context",
    ]
    validity: Validity | None = None


@dataclass(frozen=True)
class EvidenceCandidate:
    chunk_id: UUID
    document_id: UUID
    parent_id: UUID
    document_number: str | None
    article_label: str | None
    child_label: str | None
    origin: str
    retrieval_rank: int | None
    text_bytes: int
    rendered_bytes: int
    selected: bool
    reason: str


@dataclass(frozen=True)
class EvidenceContext:
    items: tuple[EvidenceItem, ...]
    rendered_text: str
    token_upper_bound: int
    max_token_upper_bound: int
    requested_articles: tuple[ArticleResolution, ...]
    omitted_chunk_ids: tuple[UUID, ...]
    status: Literal[
        "ready",
        "no_evidence",
        "article_not_found",
        "article_ambiguous",
        "partial_article_not_found",
        "partial_article_unresolved",
        "partial_context_limit",
        "context_limit_reached",
    ]
    scope_note: str | None = None
    selection_trace: tuple[EvidenceCandidate, ...] = ()


@dataclass(frozen=True)
class _Document:
    id: UUID
    title: str
    document_number: str | None
    source_filename: str
    ingestion_status: str = "ready"


@dataclass(frozen=True)
class _Parent:
    id: UUID
    document_id: UUID
    label: str | None
    content: str


@dataclass(frozen=True)
class _Child:
    id: UUID
    parent_id: UUID
    document_id: UUID
    sequence: int
    label: str | None
    content: str
    page_start: int | None
    page_end: int | None
    document: _Document
    parent: _Parent


def _fold(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text.casefold())
    without_marks = "".join(
        character
        for character in normalized
        if unicodedata.category(character) != "Mn"
    )
    return without_marks.replace("đ", "d")


def _article_number(label: str | None) -> int | None:
    if not label:
        return None
    match = _ARTICLE_LABEL_RE.match(_fold(label))
    return int(match.group(1)) if match else None


def _requested_article_numbers(question: str) -> tuple[int, ...]:
    numbers = (
        int(value)
        for value in _ARTICLE_REFERENCE_RE.findall(_fold(question))
    )
    return tuple(dict.fromkeys(numbers))


def _requests_last_article(question: str) -> bool:
    return bool(_LAST_ARTICLE_RE.search(_fold(question)))


def _query_document_scope(
    question: str,
    documents: list[_Document],
    *,
    prior_user_questions: Sequence[str] = (),
) -> tuple[set[UUID], bool]:
    """Resolve a named or conversationally inherited legal document scope."""
    folded_question = _fold(question)
    question_words = set(re.findall(r"[a-z0-9]+", folded_question))
    # An explicit number takes precedence over title matching and history.
    numbers = re.findall(r"\b\d+/(?:\d{4}/)?[a-z][a-z0-9-]*\b", folded_question)
    if numbers:
        return {d.id for d in documents if d.document_number and _fold(d.document_number) in numbers}, True
    explicit_law = bool(_LAW_WORD_RE.search(folded_question))
    matches: set[UUID] = set()

    for document in documents:
        title_without_year = _YEAR_RE.sub(" ", _fold(document.title))
        title_tokens = re.findall(r"[a-z0-9]+", title_without_year)
        title_variants = [title_tokens]
        # In Vietnamese, people commonly omit the generic leading "Bộ" when
        # referring to a Bộ luật, e.g. "luật dân sự" for "Bộ luật Dân sự".
        if title_tokens[:2] == ["bo", "luat"]:
            title_variants.append(title_tokens[1:])
        if any(
            title_words and set(title_words).issubset(question_words)
            for title_words in title_variants
        ):
            matches.add(document.id)

    if not matches and prior_user_questions:
        is_generic_reference = bool(
            _GENERIC_LAW_REFERENCE_RE.search(folded_question)
        )
        if not explicit_law or is_generic_reference:
            for previous_question in reversed(prior_user_questions):
                previous_scope, previous_law_named = _query_document_scope(
                    previous_question,
                    documents,
                )
                if previous_law_named:
                    # Keep an explicitly named but unavailable law unresolved;
                    # never borrow an older, different statute as a fallback.
                    return previous_scope, True

    return matches, explicit_law


def _to_child(
    child: Any,
    parent: Any,
    document: Any,
) -> _Child:
    return _Child(
        id=child.id,
        parent_id=parent.id,
        document_id=document.id,
        sequence=child.sequence,
        label=child.citation_label,
        content=child.content,
        page_start=child.page_start,
        page_end=child.page_end,
        document=_Document(
            id=document.id,
            title=document.title,
            document_number=document.document_number,
            source_filename=document.source_filename,
            ingestion_status=document.ingestion_status,
        ),
        parent=_Parent(
            id=parent.id,
            document_id=parent.document_id,
            label=parent.citation_label,
            content=parent.content,
        ),
    )


def _load_retrieval_children(
    session: Session,
    hits: tuple[RetrievalHit, ...],
    chunk_model,
    document_model,
) -> tuple[list[_Child], dict[UUID, tuple[float, str | None, int]]]:
    unique_hits: dict[UUID, tuple[RetrievalHit, int]] = {}
    for rank, hit in enumerate(hits, start=1):
        unique_hits.setdefault(hit.chunk_id, (hit, rank))

    if not unique_hits:
        return [], {}

    ParentChunk = aliased(chunk_model)
    rows = session.execute(
        select(chunk_model, ParentChunk, document_model)
        .join(ParentChunk, chunk_model.parent_id == ParentChunk.id)
        .join(document_model, chunk_model.document_id == document_model.id)
        .where(
            chunk_model.id.in_(unique_hits),
            ParentChunk.parent_id.is_(None),
            ParentChunk.document_id == chunk_model.document_id,
        )
    ).all()

    rows_by_id = {
        child.id: _to_child(child, parent, document)
        for child, parent, document in rows
    }
    missing_ids = set(unique_hits) - set(rows_by_id)
    if missing_ids:
        missing = ", ".join(str(chunk_id) for chunk_id in sorted(missing_ids, key=str))
        raise RuntimeError(
            "Retrieved chunk không có child/parent/document hợp lệ trong "
            f"PostgreSQL: {missing}"
        )

    metadata = {
        chunk_id: (
            float(hit.score),
            getattr(hit, "score_kind", None),
            rank,
        )
        for chunk_id, (hit, rank) in unique_hits.items()
    }
    ordered = [
        rows_by_id[chunk_id]
        for chunk_id in unique_hits
        if rows_by_id[chunk_id].document.ingestion_status == "ready"
    ]
    return ordered, metadata


def _load_sibling_children(
    session: Session,
    retrieved_children: list[_Child],
    chunk_model,
    document_model,
    *,
    question: str,
    max_articles: int,
) -> list[_Child]:
    """Load lower-priority clauses from articles supported by repeated hits."""
    if max_articles <= 0:
        return []

    children_by_parent: dict[UUID, list[_Child]] = {}
    parent_order: dict[UUID, int] = {}
    for rank, child in enumerate(retrieved_children):
        children_by_parent.setdefault(child.parent_id, []).append(child)
        parent_order.setdefault(child.parent_id, rank)

    query_terms = {
        term
        for term in re.findall(r"[a-z0-9]+", _fold(question))
        if len(term) > 2
        and term
        not in {
            "theo",
            "dieu",
            "khoan",
            "luat",
            "bo",
            "dan",
            "su",
            "trong",
            "tai",
            "cac",
            "nhung",
            "cho",
            "cua",
            "voi",
            "mot",
            "nguoi",
            "viec",
            "nao",
            "gi",
        }
    }
    def relevance(parent_id: UUID) -> int:
        first_child = children_by_parent[parent_id][0]
        article_text = " ".join(
            (
                first_child.parent.label or "",
                first_child.parent.content,
                *(child.content for child in children_by_parent[parent_id]),
            )
        )
        article_terms = set(re.findall(r"[a-z0-9]+", _fold(article_text)))
        return len(query_terms & article_terms)

    supported_parents = [
        parent_id
        for parent_id, children in children_by_parent.items()
        if len({child.id for child in children}) >= 2 or relevance(parent_id) >= 5
    ]

    supported_parents.sort(
        key=lambda parent_id: (
            -relevance(parent_id),
            -len(children_by_parent[parent_id]),
            parent_order[parent_id],
        )
    )
    selected_parents = supported_parents[:max_articles]
    if not selected_parents:
        return []

    ParentChunk = aliased(chunk_model)
    rows = session.execute(
        select(chunk_model, ParentChunk, document_model)
        .join(ParentChunk, chunk_model.parent_id == ParentChunk.id)
        .join(document_model, chunk_model.document_id == document_model.id)
        .where(
            chunk_model.parent_id.in_(selected_parents),
            chunk_model.id.not_in(
                [child.id for child in retrieved_children]
            ),
            ParentChunk.parent_id.is_(None),
            ParentChunk.document_id == chunk_model.document_id,
            document_model.ingestion_status == "ready",
        )
        .order_by(ParentChunk.sequence, chunk_model.sequence)
    ).all()

    children_by_selected_parent: dict[UUID, list[_Child]] = {}
    for child, parent, document in rows:
        children_by_selected_parent.setdefault(parent.id, []).append(
            _to_child(child, parent, document)
        )

    return [
        child
        for parent_id in selected_parents
        for child in children_by_selected_parent.get(parent_id, [])
    ]


def _load_article_context(
    session: Session,
    question: str,
    article_numbers: tuple[int, ...],
    retrieved_children: list[_Child],
    chunk_model,
    document_model,
    prior_user_questions: Sequence[str],
    requests_last_article: bool,
    eligible_ids,
) -> tuple[list[_Child], tuple[ArticleResolution, ...]]:
    if not article_numbers and not requests_last_article:
        return [], ()

    parent_rows = session.execute(
        select(chunk_model, document_model)
        .join(document_model, chunk_model.document_id == document_model.id)
        .where(
            chunk_model.parent_id.is_(None),
            document_model.id.in_(eligible_ids),
            document_model.ingestion_status == "ready",
        )
    ).all()
    documents_by_id = {
        document.id: _Document(
            id=document.id,
            title=document.title,
            document_number=document.document_number,
            source_filename=document.source_filename,
            ingestion_status=document.ingestion_status,
        )
        for _, document in parent_rows
    }
    documents = list(documents_by_id.values())
    explicit_scope, law_named = _query_document_scope(
        question,
        documents,
        prior_user_questions=prior_user_questions,
    )

    parents_by_article: dict[int, list[Any]] = {}
    for parent, _ in parent_rows:
        number = _article_number(parent.citation_label)
        if number is not None:
            parents_by_article.setdefault(number, []).append(parent)

    retrieved_document_ids_by_article: dict[int, set[UUID]] = {}
    for child in retrieved_children:
        number = _article_number(child.parent.label)
        if number is not None:
            retrieved_document_ids_by_article.setdefault(number, set()).add(
                child.document_id
            )

    chosen_parent_ids: list[UUID] = []
    resolutions: list[ArticleResolution] = []

    if requests_last_article:
        candidates = [parent for parent, _ in parent_rows]
        if explicit_scope:
            candidates = [
                parent
                for parent in candidates
                if parent.document_id in explicit_scope
            ]
        elif law_named:
            candidates = []

        candidate_document_ids = {parent.document_id for parent in candidates}
        if not candidates:
            resolutions.append(
                ArticleResolution(None, "not_found", requested_kind="last")
            )
        elif len(candidate_document_ids) > 1:
            max_article = max(
                _article_number(parent.citation_label) or 0
                for parent in candidates
            )
            titles = tuple(
                sorted(
                    documents_by_id[document_id].title
                    for document_id in candidate_document_ids
                )
            )
            resolutions.append(
                ArticleResolution(
                    max_article or None,
                    "ambiguous",
                    titles,
                    requested_kind="last",
                )
            )
        else:
            parent = max(
                candidates,
                key=lambda item: _article_number(item.citation_label) or 0,
            )
            number = _article_number(parent.citation_label)
            if number is None:
                resolutions.append(
                    ArticleResolution(None, "not_found", requested_kind="last")
                )
            else:
                chosen_parent_ids.append(parent.id)
                resolutions.append(
                    ArticleResolution(
                        number,
                        "found",
                        (documents_by_id[parent.document_id].title,),
                        requested_kind="last",
                    )
                )

    for number in article_numbers:
        candidates = parents_by_article.get(number, [])

        if explicit_scope:
            candidates = [
                parent
                for parent in candidates
                if parent.document_id in explicit_scope
            ]
        elif law_named:
            # A named law that is absent from this corpus must not fall back to
            # a same-number article in a different stored law.
            candidates = []
        else:
            retrieved_scope = retrieved_document_ids_by_article.get(number, set())
            if retrieved_scope:
                candidates = [
                    parent
                    for parent in candidates
                    if parent.document_id in retrieved_scope
                ]

        candidate_document_ids = {parent.document_id for parent in candidates}
        if not candidates:
            resolutions.append(ArticleResolution(number, "not_found"))
            continue

        if len(candidate_document_ids) != 1 or len(candidates) != 1:
            titles = tuple(
                sorted(
                    documents_by_id[document_id].title
                    for document_id in candidate_document_ids
                )
            )
            resolutions.append(ArticleResolution(number, "ambiguous", titles))
            continue

        parent = candidates[0]
        chosen_parent_ids.append(parent.id)
        resolutions.append(
            ArticleResolution(
                number,
                "found",
                (documents_by_id[parent.document_id].title,),
            )
        )

    if not chosen_parent_ids:
        return [], tuple(resolutions)

    ParentChunk = aliased(chunk_model)
    child_rows = session.execute(
        select(chunk_model, ParentChunk, document_model)
        .join(ParentChunk, chunk_model.parent_id == ParentChunk.id)
        .join(document_model, chunk_model.document_id == document_model.id)
        .where(
            chunk_model.parent_id.in_(chosen_parent_ids),
            ParentChunk.parent_id.is_(None),
            ParentChunk.document_id == chunk_model.document_id,
            document_model.ingestion_status == "ready",
        )
        .order_by(ParentChunk.sequence, chunk_model.sequence)
    ).all()
    children_by_parent: dict[UUID, list[_Child]] = {}
    for child, parent, document in child_rows:
        children_by_parent.setdefault(parent.id, []).append(
            _to_child(child, parent, document)
        )

    missing_parent_ids = set(chosen_parent_ids) - set(children_by_parent)
    if missing_parent_ids:
        missing = ", ".join(
            str(parent_id)
            for parent_id in sorted(missing_parent_ids, key=str)
        )
        raise RuntimeError(
            "Điều có trong PostgreSQL nhưng không có child hợp lệ: "
            f"{missing}"
        )

    parent_order = {
        parent_id: index
        for index, parent_id in enumerate(chosen_parent_ids)
    }
    article_children = [
        child
        for parent_id in chosen_parent_ids
        for child in children_by_parent.get(parent_id, [])
    ]
    article_children.sort(
        key=lambda child: (parent_order[child.parent_id], child.sequence)
    )
    return article_children, tuple(resolutions)


def _as_evidence_item(
    child: _Child,
    retrieval_metadata: dict[UUID, tuple[float, str | None, int]],
    *,
    fallback_origin: Literal[
        "requested_article_context", "sibling_article_context"
    ] = "requested_article_context",
) -> EvidenceItem:
    metadata = retrieval_metadata.get(child.id)
    return EvidenceItem(
        chunk_id=child.id,
        parent_id=child.parent_id,
        document_id=child.document_id,
        document_title=child.document.title,
        document_number=child.document.document_number,
        source_filename=child.document.source_filename,
        article_label=child.parent.label,
        article_heading=child.parent.content.splitlines()[0].strip(),
        child_label=child.label,
        page_start=child.page_start,
        page_end=child.page_end,
        text=child.content,
        score=metadata[0] if metadata else None,
        score_kind=metadata[1] if metadata else None,
        retrieval_rank=metadata[2] if metadata else None,
        origin="retrieval" if metadata else fallback_origin,
    )


def _render_item(index: int, item: EvidenceItem) -> str:
    document = item.document_title
    if item.document_number:
        document += f" ({item.document_number})"

    location = item.child_label or item.article_label or "Không rõ vị trí"
    pages = ""
    if item.page_start is not None:
        pages = str(item.page_start)
        if item.page_end is not None and item.page_end != item.page_start:
            pages += f"-{item.page_end}"

    lines = [
        f"[Evidence {index}]",
        f"Chunk ID: {item.chunk_id}",
        f"Document: {document}",
        f"Source: {location}",
        f"Article heading: {item.article_heading}",
        f"File: {item.source_filename}",
    ]
    if pages:
        lines.append(f"Pages: {pages}")
    lines.extend(("Text:", item.text))
    return "\n".join(lines)


def evidence_payload(items: Sequence[EvidenceItem]) -> dict:
    """Share metadata; chunk.article and article.document are zero-based indexes."""
    documents, articles, chunks = [], [], []
    document_refs, article_refs = {}, {}
    for item in items:
        doc_key = (item.document_id, item.document_title, item.document_number)
        if doc_key not in document_refs:
            document_refs[doc_key] = len(documents)
            documents.append({"title": item.document_title, "number": item.document_number})
        article_key = (item.parent_id, doc_key, item.article_label, item.article_heading)
        if article_key not in article_refs:
            article_refs[article_key] = len(articles)
            articles.append({
                "document": document_refs[doc_key],
                "label": item.article_label, "heading": item.article_heading,
            })
        clause = item.child_label
        prefix = f"{item.article_label}, " if item.article_label else ""
        if prefix and clause and clause.startswith(prefix):
            clause = clause[len(prefix):]
        pages = item.page_start
        if item.page_end is not None and item.page_end != item.page_start:
            pages = [item.page_start, item.page_end]
        chunks.append({
            "chunk_id": str(item.chunk_id), "article": article_refs[article_key],
            "clause": clause, "pages": pages, "text": item.text,
        })
    return {"documents": documents, "articles": articles, "chunks": chunks}


def _render(items: list[EvidenceItem]) -> str:
    if not items:
        return ""
    return json.dumps(evidence_payload(items), ensure_ascii=False, separators=(",", ":"))


def _token_upper_bound(text: str) -> int:
    """Count UTF-8 bytes, a conservative upper bound for byte-level tokenizers."""
    return len(text.encode("utf-8"))


def _database_dependencies():
    # Defer psycopg and database configuration imports until a build is run so
    # parsing and token-budget helpers stay testable without a live DB driver.
    from app.database import engine
    from app.models import LegalChunk, LegalDocument

    return engine, LegalChunk, LegalDocument


def _citation_validity(item: EvidenceItem, value: Validity) -> Validity:
    # Document bounds cannot resolve clause-specific dates or transitional rules.
    if item.document_number == "31/2024/QH15":
        return replace(value, uncertain=value.uncertain or item.article_label == "Điều 60",
                       scope_note="Mốc chung. Khoản 9 Điều 60 phụ thuộc hiệu lực Nghị quyết 61/2022/QH15.")
    if item.document_number == "91/2015/QH13":
        return replace(value, scope_note="Giao dịch trước ngày hiệu lực cần đối chiếu Điều 688 về chuyển tiếp.")
    return value


@traced("evidence.build")
def build_evidence_context(
    question: str,
    retrieval_results: list[RetrievalHit] | tuple[RetrievalHit, ...],
    *,
    max_token_upper_bound: int = DEFAULT_EVIDENCE_BUDGET,
    prior_user_questions: Sequence[str] = (),
    expand_retrieved_article_siblings: bool = False,
    max_sibling_articles: int = 2,
    applied_on: date | None = None,
) -> EvidenceContext:
    """Hydrate, validate, deduplicate, and bound evidence using PostgreSQL.

    UTF-8 byte count is used as a tokenizer-independent upper bound because a
    final chat model has not been selected. The generation layer should recount
    with that model's tokenizer and reserve budget for instructions and query.
    """
    if not question.strip():
        raise ValueError("Câu hỏi không được rỗng.")
    if max_token_upper_bound <= 0:
        raise ValueError("max_token_upper_bound phải lớn hơn 0.")
    if not 0 <= max_sibling_articles <= 2:
        raise ValueError("max_sibling_articles phải nằm trong khoảng 0 đến 2.")

    hits = tuple(retrieval_results)
    article_numbers = _requested_article_numbers(question)
    requests_last_article = _requests_last_article(question)

    engine, chunk_model, document_model = _database_dependencies()
    with Session(engine) as session:
        day = applied_on or application_date(question)
        validity = eligible_documents(session, day) if day else {}
        retrieved_children, retrieval_metadata = _load_retrieval_children(
            session,
            hits,
            chunk_model,
            document_model,
        )
        retrieved_children = [c for c in retrieved_children if c.document_id in validity]
        sibling_children = (
            _load_sibling_children(
                session,
                retrieved_children,
                chunk_model,
                document_model,
                question=question,
                max_articles=max_sibling_articles,
            )
            if expand_retrieved_article_siblings
            and not article_numbers
            and not requests_last_article
            else []
        )
        article_children, resolutions = _load_article_context(
            session,
            question,
            article_numbers,
            retrieved_children,
            chunk_model,
            document_model,
            prior_user_questions,
            requests_last_article, validity.keys(),
        )

    if article_numbers or requests_last_article:
        source_children = article_children
    else:
        source_children = retrieved_children + sibling_children
        # Keep the best-ranked article and its expanded clauses together;
        # unrelated hits no longer split its clauses across the budget boundary.
        groups: dict[UUID, list[_Child]] = {}
        for child in source_children:
            groups.setdefault(child.parent_id, []).append(child)
        source_children = [child for group in groups.values()
                           for child in sorted(group, key=lambda c: c.sequence)]

    deduplicated: list[_Child] = []
    seen_ids: set[UUID] = set()
    for child in source_children:
        if child.id not in seen_ids:
            seen_ids.add(child.id)
            deduplicated.append(child)

    sibling_ids = {child.id for child in sibling_children}
    candidates = [
        _as_evidence_item(
            child,
            retrieval_metadata,
            fallback_origin=(
                "sibling_article_context"
                if child.id in sibling_ids
                else "requested_article_context"
            ),
        )
        for child in deduplicated
    ]

    candidates = [replace(item, validity=_citation_validity(item, validity[item.document_id]))
                  for item in candidates]
    has_article_request = bool(article_numbers) or requests_last_article
    display = candidates
    if not has_article_request:
        # Retrieved hits claim the budget first, best rank first; sibling clauses
        # only fill what is left. Rendering keeps the clauses of an article together.
        candidates = sorted(display, key=lambda i: (i.retrieval_rank is None, i.retrieval_rank or 0))

    included: list[EvidenceItem] = []
    selected_ids: set[UUID] = set()
    for candidate in candidates:
        trial_ids = selected_ids | {candidate.chunk_id}
        trial = [item for item in display if item.chunk_id in trial_ids]
        if _token_upper_bound(_render(trial)) > max_token_upper_bound:
            break
        included, selected_ids = trial, trial_ids
    omitted = candidates[len(included):]
    omitted_ids = [item.chunk_id for item in omitted]
    needed_was_cut = bool(omitted) and (has_article_request or any(
        item.retrieval_rank is not None and item.retrieval_rank <= PROTECTED_RETRIEVAL_RANKS
        for item in omitted
    ))

    rendered = _render(included)
    upper_bound = _token_upper_bound(rendered)
    found_count = sum(item.status == "found" for item in resolutions)
    unresolved_count = len(resolutions) - found_count
    last_article = next(
        (
            item
            for item in resolutions
            if item.requested_kind == "last" and item.status == "found"
        ),
        None,
    )
    scope_note = None
    if last_article is not None:
        title = last_article.document_titles[0]
        scope_note = (
            f"Trong tài liệu hiện có về {title}, Điều "
            f"{last_article.article_number} là điều có số lớn nhất mình tìm "
            "thấy. Mình chưa thể khẳng định đây là điều cuối cùng của toàn "
            "bộ văn bản."
        )

    notes = [scope_note] if scope_note else []
    if any(item.validity and item.validity.uncertain for item in included):
        notes.append("Thiếu dữ liệu để xác nhận hiệu lực của một số nguồn tại ngày áp dụng.")
    if any(item.validity and item.validity.amended_by for item in included):
        notes.append("Có văn bản sửa đổi liên quan. Nội dung trích dẫn chưa được hợp nhất.")
    if included and omitted and not needed_was_cut:
        notes.append("Một số khoản liên quan đã được lược bớt do giới hạn độ dài; "
                     "các điều kiện, ngoại lệ nêu trên có thể chưa đầy đủ.")
    scope_note = " ".join(notes) or None

    if not included:
        if has_article_request and any(
            item.status == "ambiguous" for item in resolutions
        ):
            status = "article_ambiguous"
        elif has_article_request and unresolved_count:
            status = "article_not_found"
        elif candidates:
            status = "context_limit_reached"
        else:
            status = "no_evidence"
    elif has_article_request and unresolved_count:
        status = (
            "partial_article_not_found"
            if any(item.status == "not_found" for item in resolutions)
            else "partial_article_unresolved"
        )
    elif needed_was_cut:
        status = "partial_context_limit"
    else:
        status = "ready"

    prefix_bytes = [0] + [len(_render(candidates[:i]).encode("utf-8")) for i in range(1, len(candidates) + 1)]
    selection_trace = tuple(
        EvidenceCandidate(
            chunk_id=item.chunk_id,
            document_id=item.document_id,
            parent_id=item.parent_id,
            document_number=item.document_number,
            article_label=item.article_label,
            child_label=item.child_label,
            origin=item.origin,
            retrieval_rank=item.retrieval_rank,
            text_bytes=len(item.text.encode("utf-8")),
            rendered_bytes=prefix_bytes[index] - prefix_bytes[index - 1],
            selected=item.chunk_id in selected_ids,
            reason=(
                "selected" if item.chunk_id in selected_ids
                else "exceeds_budget" if index == len(included) + 1
                else "after_budget_stop"
            ),
        )
        for index, item in enumerate(candidates, start=1)
    )
    # Public logs contain only counts/status; source identities stay in the
    # operator's diagnostic report, never raw text or user input in logs.
    event(
        "evidence.selection",
        evidence_status=status,
        candidate_count=len(candidates),
        evidence_count=len(included),
        omitted_evidence_count=len(omitted_ids),
        context_bytes=upper_bound,
        context_limit_bytes=max_token_upper_bound,
        candidate_bytes=len(_render(candidates).encode("utf-8")),
    )
    return EvidenceContext(
        items=tuple(included),
        rendered_text=rendered,
        token_upper_bound=upper_bound,
        max_token_upper_bound=max_token_upper_bound,
        requested_articles=resolutions,
        omitted_chunk_ids=tuple(omitted_ids),
        status=status,
        scope_note=scope_note,
        selection_trace=selection_trace,
    )
