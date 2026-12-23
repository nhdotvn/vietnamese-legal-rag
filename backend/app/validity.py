"""Corpus metadata policy. Bounds are inclusive calendar days in Vietnam."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select

DATE_PATTERN = r"(?<![\d/])(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4}|\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4})(?![\d/])"


# Treat a before-clause as historical only when it refers to a change in the law.
BEFORE_LAW_CHANGE = (r"\btrước khi\s+(?:(?:có\s+)?(?:bộ\s+luật|luật|nghị định|thông tư|quy định)\b|"
                     r"(?:(?:được|bị)\s+)?(?:sửa đổi|thay thế)(?=\s*(?:$|[,;:.?!]|thì\b|là\b)))")


def application_date(text: str) -> date | None:
    """Never guess between multiple dates or default a historical request to today."""
    if re.search(r"\b(?:trước|sau)\s+(?:ngày\s+)?" + DATE_PATTERN, text, re.I):
        return None
    dates = set()
    for raw in re.findall(DATE_PATTERN, text, re.I):
        a, b, c = map(int, re.findall(r"\d+", raw))
        try:
            dates.add(date(a, b, c) if re.match(r"^\d{4}-", raw) else date(c, b, a))
        except ValueError:
            return None
    if dates:
        return dates.pop() if len(dates) == 1 else None
    if re.search(BEFORE_LAW_CHANGE, text, re.I) or re.search(
            r"\b(trước đây|trước kia|lúc đó|năm ngoái|tháng trước|hôm qua|thời điểm đó|ngày xưa|"
            r"lịch sử\s+(?:hiệu lực|sửa đổi|văn bản|pháp luật|quy định)|(?:trong|phiên bản)\s+lịch sử|"
            r"(?:năm|trước|sau)\s+\d{4}|tháng\s+\d{1,2}/\d{4})\b", text, re.I):
        return None
    return datetime.now(timezone(timedelta(hours=7))).date()


@dataclass(frozen=True)
class Validity:
    applied_on: date
    effective_from: date | None
    effective_to: date | None
    document_type: str | None
    amends: tuple[str, ...]
    replaces: tuple[str, ...]
    amended_by: tuple[str, ...]
    uncertain: bool
    scope_note: str | None = None

    def snapshot(self) -> dict:
        """JSON-safe metadata for persisted citations, independent of later edits."""
        return {
            "applied_on": self.applied_on.isoformat(),
            "effective_from": self.effective_from.isoformat() if self.effective_from else None,
            "effective_to": self.effective_to.isoformat() if self.effective_to else None,
            "document_type": self.document_type,
            "amends": list(self.amends),
            "replaces": list(self.replaces),
            "amended_by": list(self.amended_by),
            "uncertain": self.uncertain,
            **({"scope_note": self.scope_note} if self.scope_note else {}),
        }


def eligible_documents(session, day: date):
    from app.models import LegalDocument

    docs = list(session.scalars(select(LegalDocument).where(LegalDocument.ingestion_status == "ready")))
    replaced, uncertain = set(), set()
    amendments = {}
    for doc in docs:
        if doc.effective_from and doc.effective_from > day:
            continue
        # Expiry of a successor does not revive its predecessor.
        for number in doc.replaces:
            (replaced if doc.effective_from else uncertain).add(number.casefold())
        for number in doc.amends:
            amendments.setdefault(number.casefold(), []).append(doc.document_number or doc.title)
            if not doc.effective_from:
                uncertain.add(number.casefold())
    result = {}
    for doc in docs:
        number = (doc.document_number or "").casefold()
        if (number in replaced or (doc.effective_from and day < doc.effective_from)
                or (doc.effective_to and day > doc.effective_to)):
            continue
        result[doc.id] = Validity(day, doc.effective_from, doc.effective_to, doc.document_type,
                                  tuple(doc.amends), tuple(doc.replaces), tuple(sorted(amendments.get(number, ()))),
                                  not doc.effective_from or not number or number in uncertain)
    return result


_turn_filters = ContextVar("turn_filters", default=None)


@contextmanager
def turn_filters():
    # copy_context shares this state with dense, keyword and issue workers.
    token = _turn_filters.set((Lock(), {}))
    try:
        yield
    finally:
        _turn_filters.reset(token)


def document_filter(day):
    state = _turn_filters.get()
    if state is None:
        return _load_filter(day)
    lock, filters = state
    with lock:
        if day not in filters:
            filters[day] = _load_filter(day)
        return filters[day]


def _load_filter(day):
    from app.database import engine
    from qdrant_client import models
    from sqlalchemy.orm import Session

    with Session(engine) as session:
        ids = eligible_documents(session, day)
    if not ids:
        return None
    return models.FieldCondition(key="document_id", match=models.MatchAny(any=[str(key) for key in ids]))

DATE_PROMPT = "Bạn muốn áp dụng quy định tại ngày nào? Vui lòng nêu một ngày theo dạng ngày/tháng/năm."

def without_date_suffix(text: str) -> str:
    return re.sub(rf"\s+(?:(?:tại|vào|áp dụng)\s+)?(?:ngày\s+)?{DATE_PATTERN}[.?!]?$", "", text.strip(), flags=re.I)
