"""Verify persistent ingestion-job creation and SHA-256 duplicate handling."""

import hashlib
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import engine
from app.ingestion.api import UPLOAD_DIR
from app.ingestion.jobs import (
    IngestionJobError,
    create_ingestion_job,
    get_ingestion_job,
)
from app.models import IngestionJob


def main() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    upload_id = uuid4()
    upload_path = UPLOAD_DIR / f"{upload_id}.pdf"
    content = b"%PDF-1.7\nVietLaw ingestion-job verification fixture."
    upload_path.write_bytes(content)
    source_hash = hashlib.sha256(content).hexdigest()
    job_id = None

    try:
        job = create_ingestion_job(
            title="Verification fixture",
            document_number="TEST/INGESTION",
            source_filename="verification.pdf",
            stored_path=upload_path,
            source_sha256=source_hash,
            file_size_bytes=len(content),
        )
        job_id = job.id
        persisted = get_ingestion_job(job.id)
        if persisted.status != "queued" or persisted.source_sha256 != source_hash:
            raise AssertionError("Job không được lưu bền vững đúng trạng thái.")

        try:
            create_ingestion_job(
                title="Duplicate fixture",
                document_number=None,
                source_filename="duplicate.pdf",
                stored_path=upload_path,
                source_sha256=source_hash,
                file_size_bytes=len(content),
            )
        except IngestionJobError as error:
            if error.code != "duplicate_upload" or error.related_id != job.id:
                raise
        else:
            raise AssertionError("Không chặn upload lặp theo SHA-256.")

        print(f"PASS job persistence: {job.id}")
        print("PASS SHA-256 duplicate guard")
    finally:
        if job_id is not None:
            with Session(engine) as session, session.begin():
                job = session.scalar(
                    select(IngestionJob).where(IngestionJob.id == job_id)
                )
                if job is not None:
                    session.delete(job)
        upload_path.unlink(missing_ok=True)
        try:
            UPLOAD_DIR.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
