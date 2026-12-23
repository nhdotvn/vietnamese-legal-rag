"""PostgreSQL-backed lifecycle and leasing for document ingestion jobs."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import engine
from app.models import AuditEvent, IngestionJob, LegalDocument


LEASE_DURATION = timedelta(minutes=5)


class IngestionJobError(Exception):
    def __init__(self, code: str, message: str, *, related_id: UUID | None = None):
        super().__init__(message)
        self.code = code
        self.related_id = related_id


class LeaseLostError(RuntimeError):
    pass


def _check_lease(job, token):
    if token is not None and (job is None or job.status != "running" or job.lease_token != token
                              or job.lease_expires_at is None or job.lease_expires_at <= datetime.now(timezone.utc)):
        raise LeaseLostError("ingestion_lease_lost")


def create_ingestion_job(
    *,
    title: str,
    document_number: str | None,
    source_filename: str,
    stored_path: Path,
    source_sha256: str,
    file_size_bytes: int,
    source_object_key: str | None = None,
    created_by: UUID | None = None,
    validity: dict | None = None,
) -> IngestionJob:
    old_path: Path | None = None
    try:
        with Session(engine) as session, session.begin():
            existing_document = session.scalar(
                select(LegalDocument).where(
                    LegalDocument.source_sha256 == source_sha256
                )
            )
            if (
                existing_document is not None
                and existing_document.ingestion_status == "ready"
            ):
                raise IngestionJobError(
                    "duplicate_document",
                    "Nội dung PDF này đã có trong hệ thống.",
                    related_id=existing_document.id,
                )

            job = session.scalar(
                select(IngestionJob)
                .where(IngestionJob.source_sha256 == source_sha256)
                .with_for_update()
            )
            if job is not None:
                if job.status != "failed":
                    raise IngestionJobError(
                        "duplicate_upload",
                        "File này đang được xử lý hoặc đã được xử lý trước đó.",
                        related_id=job.id,
                    )
                old_path = Path(job.stored_path)
                job.title = title
                job.document_number = document_number
                for key, value in (validity or {}).items():
                    setattr(job, key, value)
                job.source_filename = source_filename
                job.stored_path = str(stored_path)
                job.source_object_key = source_object_key
                job.created_by = created_by
                job.lease_token = None
                job.file_size_bytes = file_size_bytes
                job.status = "queued"
                job.stage = "queued"
                job.progress_current = 0
                job.progress_total = None
                job.attempt_count = 0
                job.next_attempt_at = datetime.now(timezone.utc)
                job.lease_expires_at = None
                job.error_code = None
                job.error_message = None
                job.started_at = None
                job.completed_at = None
                job.updated_at = datetime.now(timezone.utc)
                session.flush()
                job_id = job.id
            else:
                job = IngestionJob(
                    title=title,
                    document_number=document_number, **(validity or {}),
                    source_filename=source_filename,
                    stored_path=str(stored_path),
                    source_object_key=source_object_key,
                    created_by=created_by,
                    source_sha256=source_sha256,
                    file_size_bytes=file_size_bytes,
                )
                session.add(job)
                session.flush()
                job_id = job.id
            if created_by is not None:
                session.add(AuditEvent(actor_id=created_by, action="document.uploaded", target_id=str(job_id), details={}))
    except IntegrityError as exc:
        with Session(engine) as session:
            existing_job_id = session.scalar(
                select(IngestionJob.id).where(
                    IngestionJob.source_sha256 == source_sha256
                )
            )
        if existing_job_id is not None:
            raise IngestionJobError(
                "duplicate_upload",
                "File này đang được xử lý hoặc đã được xử lý trước đó.",
                related_id=existing_job_id,
            ) from exc
        raise

    if old_path is not None and old_path != stored_path:
        try:
            old_path.unlink(missing_ok=True)
        except OSError:
            pass
    return get_ingestion_job(job_id)


def get_ingestion_job(job_id: UUID) -> IngestionJob:
    with Session(engine) as session:
        job = session.get(IngestionJob, job_id)
        if job is None:
            raise IngestionJobError("job_not_found", "Không tìm thấy job ingest.")
        return job


def list_ingestion_jobs(limit: int = 50) -> list[IngestionJob]:
    with Session(engine) as session:
        return list(
            session.scalars(
                select(IngestionJob)
                .order_by(IngestionJob.created_at.desc())
                .limit(limit)
            )
        )


def retry_ingestion_job(job_id: UUID, *, actor_id: UUID | None = None) -> IngestionJob:
    with Session(engine) as session, session.begin():
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.id == job_id)
            .with_for_update()
        )
        if job is None:
            raise IngestionJobError("job_not_found", "Không tìm thấy job ingest.")
        if job.status != "failed":
            raise IngestionJobError(
                "job_not_retryable",
                "Chỉ có thể thử lại job đang ở trạng thái thất bại.",
                related_id=job.id,
            )
        if not job.source_object_key and not Path(job.stored_path).is_file():
            raise IngestionJobError(
                "uploaded_file_missing",
                "Không tìm thấy file đã tải lên để thử lại.",
                related_id=job.id,
            )
        job.status = "queued"
        job.stage = "queued"
        job.progress_current = 0
        job.progress_total = None
        job.attempt_count = 0
        job.next_attempt_at = datetime.now(timezone.utc)
        job.lease_expires_at = None
        job.lease_token = None
        job.error_code = None
        job.error_message = None
        job.started_at = None
        job.completed_at = None
        job.updated_at = datetime.now(timezone.utc)
        session.flush()
        if actor_id is not None:
            session.add(AuditEvent(actor_id=actor_id, action="ingestion.retried", target_id=str(job_id), details={}))
    return get_ingestion_job(job_id)


def claim_next_job() -> IngestionJob | None:
    now = datetime.now(timezone.utc)
    with Session(engine) as session, session.begin():
        expired = session.scalars(
            select(IngestionJob)
            .where(
                IngestionJob.status == "running",
                IngestionJob.lease_expires_at < now,
            )
            .with_for_update(skip_locked=True)
        ).all()
        for job in expired:
            if job.attempt_count >= job.max_attempts:
                job.status = "failed"
                job.stage = "failed"
                job.error_code = "worker_lease_expired"
                job.error_message = "Worker dừng trước khi hoàn tất; đã hết số lần thử tự động."
                job.completed_at = now
                if job.document_id is not None:
                    document = session.get(LegalDocument, job.document_id)
                    if document is not None:
                        document.ingestion_status = "failed"
            else:
                job.status = "retry_wait"
                job.stage = "retry_wait"
                job.next_attempt_at = now
                if job.document_id is not None:
                    document = session.get(LegalDocument, job.document_id)
                    if document is not None:
                        document.ingestion_status = "indexing"
            job.lease_expires_at = None
            job.lease_token = None
            job.updated_at = now

        job = session.scalar(
            select(IngestionJob)
            .where(
                IngestionJob.status.in_(("queued", "retry_wait")),
                IngestionJob.next_attempt_at <= now,
                IngestionJob.attempt_count < IngestionJob.max_attempts,
            )
            .order_by(IngestionJob.created_at)
            .with_for_update(skip_locked=True)
            .limit(1)
        )
        if job is None:
            return None
        job.status = "running"
        job.stage = "starting"
        job.attempt_count += 1
        job.progress_current = 0
        job.progress_total = None
        job.started_at = now
        job.updated_at = now
        job.lease_expires_at = now + LEASE_DURATION
        job.lease_token = uuid4()
        session.flush()
        job_id = job.id
    return get_ingestion_job(job_id)


def update_job_progress(
    job_id: UUID,
    *,
    stage: str | None = None,
    progress_current: int | None = None,
    progress_total: int | None = None,
    renew_lease: bool = True,
    lease_token: UUID | None = None,
) -> None:
    values: dict[str, object] = {"updated_at": datetime.now(timezone.utc)}
    if stage is not None:
        values["stage"] = stage
    if progress_current is not None:
        values["progress_current"] = progress_current
    if progress_total is not None:
        values["progress_total"] = progress_total
    if renew_lease:
        values["lease_expires_at"] = datetime.now(timezone.utc) + LEASE_DURATION
    with Session(engine) as session, session.begin():
        query = update(IngestionJob).where(IngestionJob.id == job_id, IngestionJob.status == "running")
        if lease_token is not None:
            query = query.where(IngestionJob.lease_token == lease_token, IngestionJob.lease_expires_at > datetime.now(timezone.utc))
        result = session.execute(query.values(**values))
        if lease_token is not None and result.rowcount != 1:
            raise LeaseLostError("ingestion_lease_lost")


def set_document_ingestion_status(document_id: UUID, status_value: str) -> None:
    if status_value not in {"indexing", "ready", "failed"}:
        raise ValueError("Trạng thái tài liệu không hợp lệ.")
    with Session(engine) as session, session.begin():
        document = session.get(LegalDocument, document_id)
        if document is None:
            raise IngestionJobError(
                "document_not_found", "Không tìm thấy tài liệu ingest."
            )
        document.ingestion_status = status_value


def attach_document_to_job(job_id: UUID, document_id: UUID, *, lease_token: UUID | None = None) -> None:
    with Session(engine) as session, session.begin():
        job = session.get(IngestionJob, job_id, with_for_update=True)
        _check_lease(job, lease_token)
        document = session.get(LegalDocument, document_id)
        if job is None or document is None:
            raise IngestionJobError(
                "document_attachment_missing",
                "Không tìm thấy job hoặc tài liệu để liên kết.",
            )
        document.ingestion_status = "indexing"
        job.document_id = document_id
        job.stage = "indexing"
        job.progress_current = 0
        job.progress_total = None
        job.updated_at = datetime.now(timezone.utc)


def complete_ingestion_job(job_id: UUID, document_id: UUID, *, lease_token: UUID | None = None) -> None:
    now = datetime.now(timezone.utc)
    with Session(engine) as session, session.begin():
        document = session.get(LegalDocument, document_id)
        job = session.get(IngestionJob, job_id, with_for_update=True)
        _check_lease(job, lease_token)
        if document is None or job is None:
            raise IngestionJobError(
                "completion_record_missing",
                "Không tìm thấy job hoặc tài liệu để hoàn tất ingest.",
            )
        document.ingestion_status = "ready"
        job.document_id = document_id
        job.status = "ready"
        job.stage = "ready"
        job.progress_current = job.progress_total or job.progress_current
        job.lease_expires_at = None
        job.lease_token = None
        job.error_code = None
        job.error_message = None
        job.completed_at = now
        job.updated_at = now
        if job.created_by is not None:
            session.add(AuditEvent(actor_id=job.created_by, action="document.published", target_id=str(document_id), details={"job_id": str(job_id)}))


def fail_ingestion_job(
    job_id: UUID,
    *,
    error_code: str,
    error_message: str,
    retryable: bool,
    lease_token: UUID | None = None,
) -> bool:
    now = datetime.now(timezone.utc)
    with Session(engine) as session, session.begin():
        job = session.get(IngestionJob, job_id, with_for_update=True)
        _check_lease(job, lease_token)
        if job is None:
            return False
        should_retry = retryable and job.attempt_count < job.max_attempts
        job.status = "retry_wait" if should_retry else "failed"
        job.stage = job.status
        job.next_attempt_at = now + timedelta(
            seconds=min(2 ** job.attempt_count, 300)
        )
        job.lease_expires_at = None
        job.lease_token = None
        job.error_code = error_code[:80]
        job.error_message = error_message[:1500]
        job.completed_at = None if should_retry else now
        job.updated_at = now
        if job.document_id is not None:
            document = session.get(LegalDocument, job.document_id)
            if document is not None:
                document.ingestion_status = (
                    "indexing" if should_retry else "failed"
                )
        return should_retry


def job_file_path(job: IngestionJob) -> Path:
    return Path(job.stored_path)
