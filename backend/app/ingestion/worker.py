"""Durable leased ingestion: long-running locally, finite drain on Cloud Run."""

import argparse
import hashlib
import logging
import os
import signal
import threading
import time
from datetime import datetime, timezone
from typing import Callable

from pypdf.errors import PdfReadError
from sqlalchemy import text

from app.config import validate_settings
from app.database import engine
from app.ingestion.api import UPLOAD_DIR
from app.ingestion.indexing import audit_document_index, index_chunks
from app.ingestion.jobs import (
    IngestionJob, LeaseLostError, attach_document_to_job, claim_next_job,
    complete_ingestion_job, fail_ingestion_job, update_job_progress,
)
from app.ingestion.service import ingest_pdf
from app.ingestion.storage import source_file
from app.observability import bind_context, configure, event, flush, operation

POLL_SECONDS = float(os.getenv("INGESTION_POLL_SECONDS", "2"))
HEARTBEAT_SECONDS = 30


def _is_retryable(error: Exception) -> bool:
    return not isinstance(error, (ValueError, PdfReadError, FileNotFoundError))


def _heartbeat(job_id, stop, lost, lease):
    while not stop.wait(HEARTBEAT_SECONDS):
        try:
            update_job_progress(job_id, renew_lease=True, **lease)
        except Exception as exc:
            lost.set()
            event("ingestion.heartbeat_failed", level=logging.WARNING,
                  job_id=str(job_id), exception_type=type(exc).__name__)
            return


def process_job(job: IngestionJob) -> bool:
    lease = {"lease_token": job.lease_token} if getattr(job, "lease_token", None) else {}
    stop, lost = threading.Event(), threading.Event()
    heartbeat = threading.Thread(target=_heartbeat, args=(job.id, stop, lost, lease), daemon=True)
    def guard():
        if lost.is_set():
            raise LeaseLostError("ingestion_lease_lost")
        update_job_progress(job.id, **lease)

    with bind_context(job_id=str(job.id), attempt=job.attempt_count):
        with operation("ingestion.job") as span:
            started = time.perf_counter()
            heartbeat.start()
            try:
                scheduled = max(job.created_at, getattr(job, "next_attempt_at", None) or job.created_at)
                event("ingestion.started", queue_wait_ms=max(0, (datetime.now(timezone.utc)-scheduled).total_seconds()*1000))
                with source_file(job) as path:
                    guard()
                    if not path.is_file():
                        raise FileNotFoundError("uploaded_file_missing")
                    if hashlib.sha256(path.read_bytes()).hexdigest() != job.source_sha256:
                        raise ValueError("uploaded_file_hash_mismatch")
                    update_job_progress(job.id, stage="parsing", progress_current=0, **lease)
                    with operation("ingestion.parse_chunk"):
                        result = ingest_pdf(pdf_path=path, title=job.title, document_number=job.document_number,
                                            document_status="indexing", source_filename=job.source_filename,
                                            validity=job.validity_fields())
                    guard()
                    attach_document_to_job(job.id, result.document_id, **lease)
                    update_job_progress(job.id, stage="indexing", progress_current=0, **lease)
                    indexed = index_chunks(
                        document_id=result.document_id, ensure_lease=guard,
                        on_progress=lambda current, total: update_job_progress(
                            job.id, stage="indexing", progress_current=current, progress_total=total, **lease),
                    )
                    update_job_progress(job.id, stage="finalizing", progress_current=indexed.total,
                                        progress_total=indexed.total, **lease)
                    audit_document_index(result.document_id, ensure_lease=guard)
                    guard()
                    complete_ingestion_job(job.id, result.document_id, **lease)
                event("ingestion.completed", outcome="ready", duration_ms=(time.perf_counter()-started)*1000)
                return True
            except LeaseLostError:
                event("ingestion.lease_lost", level=logging.WARNING, outcome="lease_lost")
                return False
            except Exception as exc:
                from opentelemetry.trace import Status, StatusCode
                span.set_status(Status(StatusCode.ERROR))
                retryable = _is_retryable(exc)
                error_code = "uploaded_file_missing" if isinstance(exc, FileNotFoundError) else (
                    "invalid_or_unsupported_pdf" if not retryable else "ingestion_failed")
                try:
                    retry = fail_ingestion_job(job.id, error_code=error_code,
                        error_message=f"{type(exc).__name__}: xử lý tài liệu thất bại.", retryable=retryable, **lease)
                except LeaseLostError:
                    retry = False
                event("ingestion.completed", level=logging.ERROR, outcome="retry_wait" if retry else "failed",
                      error_code=error_code, exception_type=type(exc).__name__, duration_ms=(time.perf_counter()-started)*1000)
                return False
            finally:
                stop.set()
                heartbeat.join(timeout=1)


def run_worker(*, stop_requested: Callable[[], bool] = lambda: False,
               poll_seconds: float = POLL_SECONDS, drain: bool = False,
               max_jobs: int = 10, max_seconds: int = 900) -> int:
    started, processed = time.monotonic(), 0
    # The next long-running instance waits for the old instance during redeploy.
    with engine.connect() as connection:
        while True:
            if stop_requested():
                return 0
            locked = connection.execute(text("SELECT pg_try_advisory_lock(9348514)")).scalar()
            connection.commit()
            if locked:
                break
            event("worker.already_running")
            if drain:
                return 0
            time.sleep(poll_seconds)
        try:
            event("worker.started")
            while not stop_requested():
                if drain and (processed >= max_jobs or time.monotonic()-started >= max_seconds):
                    break
                job = claim_next_job()
                if job is None:
                    if drain:
                        break
                    time.sleep(poll_seconds)
                    continue
                process_job(job)
                processed += 1
            return processed
        finally:
            connection.execute(text("SELECT pg_advisory_unlock(9348514)"))
            connection.commit()
            event("worker.stopped", processed_count=processed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drain", action="store_true")
    parser.add_argument("--max-jobs", type=int, default=10)
    parser.add_argument("--max-seconds", type=int, default=900)
    args = parser.parse_args()
    configure()
    validate_settings()
    stopping = threading.Event()
    previous_handlers = {}
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.signal(signum, lambda *_: stopping.set())
        run_worker(stop_requested=stopping.is_set, drain=args.drain, max_jobs=args.max_jobs, max_seconds=args.max_seconds)
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        flush(1000)


if __name__ == "__main__":
    main()
