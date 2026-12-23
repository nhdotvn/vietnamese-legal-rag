"""Backfill document type and common effective date for the two reviewed, partial PDFs.

31/2024/QH15 starts on 2024-08-01 (as amended by 43/2024/QH15); 91/2015/QH13 starts on 2017-01-01.
Run from backend/: `python -m scripts.demo_validity` previews the rows, `--apply` updates documents
and jobs in one transaction. Chunks and vectors are not changed.
"""
import argparse
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import engine
from app.models import IngestionJob, LegalDocument

# Pin the reviewed editions, not arbitrary uploads with matching filenames or numbers.
SOURCES = {
    "31/2024/QH15": ("2558044082ee768192a311aee548eb9fae4daada546013aa5181eb91c8842637",
                     "Luật", date(2024, 8, 1)),
    "91/2015/QH13": ("e8a97fb2f060f944a7d87716176de06e9fbd1d8049006797fea8185f253b5a6e",
                     "Bộ luật", date(2017, 1, 1)),
}


def backfill(db: Session) -> int:
    changes = []
    for number, (digest, kind, start) in SOURCES.items():
        for model in (LegalDocument, IngestionJob):
            row = db.scalar(select(model).where(model.source_sha256 == digest).with_for_update())
            if row is None or row.document_number != number:
                raise ValueError(f"{number}: missing or mismatched {model.__name__}")
            if (row.ingestion_status if isinstance(row, LegalDocument) else row.status) != "ready":
                raise ValueError(f"{number}: not ready")
            if row.document_type not in (None, kind) or row.effective_from not in (None, start) or row.effective_to:
                raise ValueError(f"{number}: conflicting validity metadata")
            if row.document_type is None or row.effective_from is None:
                changes.append((row, kind, start))
    for row, kind, start in changes:
        row.document_type, row.effective_from = kind, start
    return len(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if engine.url.database != "vietlaw_v2":
        parser.error("Expected database vietlaw_v2")
    with Session(engine) as db:
        count = backfill(db)
        if args.apply:
            db.commit()
        print("Updated" if args.apply else "Would update", count, "rows")
