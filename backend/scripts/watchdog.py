"""Independent read-only ingestion checks plus abandoned chat expiry."""
import argparse
import logging
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import validate_settings
from app.database import engine
from app.ingestion.dispatch import dispatch_worker
from app.models import IngestionJob
from app.observability import configure, event, flush
from app.turns import expire_abandoned, prune_responses


def inspect_queue() -> dict:
    now = datetime.now(timezone.utc)
    with Session(engine) as db:
        eligible = (IngestionJob.status.in_(("queued", "retry_wait")), IngestionJob.next_attempt_at <= now)
        queued, oldest = db.execute(select(func.count(), func.min(IngestionJob.created_at)).where(*eligible)).one()
        expired = db.scalar(select(func.count()).select_from(IngestionJob).where(IngestionJob.status == "running", IngestionJob.lease_expires_at < now))
        failed = db.scalar(select(func.count()).select_from(IngestionJob).where(IngestionJob.status == "failed"))
    return {"queued_count": queued, "expired_count": expired or 0, "failed_count": failed or 0,
            "oldest_queued_seconds": max(0, (now-oldest).total_seconds()) if oldest else 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dispatch", action="store_true")
    args = parser.parse_args()
    configure()
    validate_settings()
    try:
        snapshot = inspect_queue()
        event("queue.snapshot", **snapshot)
        if snapshot["expired_count"] or snapshot["oldest_queued_seconds"] >= 600:
            event("queue.stalled", level=logging.WARNING, **snapshot)
        expire_abandoned(engine)
        prune_responses(engine)
        if args.dispatch and (snapshot["queued_count"] or snapshot["expired_count"]):
            dispatch_worker()
    except Exception as exc:
        event("watchdog.failed", level=logging.ERROR, exception_type=type(exc).__name__)
        raise SystemExit(1) from None
    finally:
        flush(1000)


if __name__ == "__main__":
    main()
