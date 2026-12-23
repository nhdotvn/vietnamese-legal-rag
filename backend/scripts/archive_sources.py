"""Archive immutable PDFs, including sources imported before the upload API existed."""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import engine
from app.ingestion.api import MAX_UPLOAD_BYTES, UPLOAD_DIR
from app.ingestion.storage import remove_source, source_file, store_source
from app.models import AuditEvent, IngestionJob, LegalDocument, UserProfile
from app.observability import configure, event


def attach(document_id: UUID, source: Path, actor_id: UUID, replace: bool = False):
    if not source.is_file() or source.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError("source_missing_or_too_large")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with Session(engine) as db:
        actor = db.get(UserProfile, actor_id)
        doc = db.get(LegalDocument, document_id)
        if actor is None or actor.role != "admin" or not actor.is_active:
            raise ValueError("active_admin_required")
        if doc is None or doc.ingestion_status != "ready" or doc.source_sha256 != digest:
            raise ValueError("source_does_not_match_ready_document")
        previous = db.scalar(select(IngestionJob).where(IngestionJob.source_sha256 == digest))
        if previous and previous.status != "ready":
            raise ValueError("source_job_must_be_ready")
        if previous and previous.source_object_key and not replace:
            raise ValueError("source_already_archived_use_replace_explicitly")
        title, number = doc.title, doc.document_number
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    upload_id = uuid4()
    local = UPLOAD_DIR/f"{upload_id}.pdf"
    shutil.copyfile(source, local)
    object_key = None
    try:
        object_key = store_source(local, upload_id, digest)
        with Session(engine) as db, db.begin():
            job = db.scalar(select(IngestionJob).where(IngestionJob.source_sha256 == digest).with_for_update())
            if job and job.status != "ready":
                raise ValueError("source_job_changed")
            if job is None:
                job = IngestionJob(title=title, document_number=number, source_filename=source.name[:255],
                    source_sha256=digest, file_size_bytes=source.stat().st_size, status="ready", stage="ready",
                    document_id=document_id, completed_at=datetime.now(timezone.utc))
                db.add(job)
            job.stored_path, job.source_object_key, job.created_by = str(local), object_key, actor_id
            db.add(AuditEvent(actor_id=actor_id, action="operator.source_archived", target_id=str(document_id), details={}))
    except Exception:
        local.unlink(missing_ok=True)
        if object_key:
            remove_source(object_key)
        raise
    if object_key:
        local.unlink(missing_ok=True)
    event("source.archived", document_id=str(document_id))


def backup(output: Path):
    if output.exists():
        raise ValueError("backup_destination_must_be_new")
    with Session(engine) as db:
        docs = list(db.scalars(select(LegalDocument).where(LegalDocument.ingestion_status == "ready")))
        jobs = list(db.scalars(select(IngestionJob).where(IngestionJob.status == "ready")))
        by_document = {job.document_id: job for job in jobs}
        if any(doc.id not in by_document or doc.source_sha256 != by_document[doc.id].source_sha256 for doc in docs):
            raise ValueError("archive_all_legacy_sources_before_backup")
    output.mkdir(parents=True, mode=0o700)
    manifest = []
    for document in docs:
        job = by_document[document.id]
        with source_file(job) as source:
            if hashlib.sha256(source.read_bytes()).hexdigest() != document.source_sha256:
                raise ValueError("source_hash_mismatch")
            filename = f"{document.id}-{document.source_sha256}.pdf"
            shutil.copyfile(source, output/filename)
            (output/filename).chmod(0o600)
        manifest.append({"document_id": str(document.id), "sha256": document.source_sha256, "file": filename})
    (output/"manifest.json").write_text(json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "sources": manifest}, indent=2), encoding="utf-8")
    event("source.backup_completed", processed_count=len(manifest))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    upload = sub.add_parser("attach")
    upload.add_argument("--document-id", type=UUID, required=True)
    upload.add_argument("--file", type=Path, required=True)
    upload.add_argument("--actor-id", type=UUID, required=True)
    upload.add_argument("--replace", action="store_true")
    export = sub.add_parser("backup")
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure()
    if args.command == "attach":
        attach(args.document_id, args.file, args.actor_id, args.replace)
    else:
        backup(args.output)


if __name__ == "__main__":
    main()
