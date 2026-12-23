"""Upload and monitor PDF ingestion jobs."""

import hashlib
import asyncio
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, ConfigDict

from app.database import PROJECT_ROOT
from app.ingestion.jobs import (
    IngestionJobError,
    create_ingestion_job,
    get_ingestion_job,
    list_ingestion_jobs,
    retry_ingestion_job,
)
from app.models import IngestionJob
from app.auth import CurrentUser, require_admin
from app.ingestion.storage import store_source, remove_source
from app.ingestion.dispatch import dispatch_worker
from app.observability import event


router = APIRouter(tags=["documents"], dependencies=[Depends(require_admin)])
configured_upload_dir = Path(
    os.getenv("INGESTION_UPLOAD_DIR", "backend/data/uploads")
)
UPLOAD_DIR = (
    configured_upload_dir
    if configured_upload_dir.is_absolute()
    else PROJECT_ROOT / configured_upload_dir
).resolve()
MAX_UPLOAD_BYTES = int(os.getenv("MAX_PDF_UPLOAD_BYTES", str(20 * 1024 * 1024)))
UPLOAD_CHUNK_BYTES = 1024 * 1024


class IngestionJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    document_number: str | None
    document_type: str | None = None
    effective_from: date | None = None
    effective_to: date | None = None
    amends: list[str] = []
    replaces: list[str] = []
    source_filename: str
    file_size_bytes: int
    status: Literal["queued", "running", "retry_wait", "ready", "failed"]
    stage: str
    progress_current: int
    progress_total: int | None
    attempt_count: int
    max_attempts: int
    document_id: UUID | None
    error_code: str | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


def _safe_filename(filename: str | None) -> str:
    name = (filename or "document.pdf").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^\w.() -]", "_", name, flags=re.UNICODE).strip(" .")
    return (name or "document.pdf")[:255]


async def _save_pdf(file: UploadFile, destination: Path) -> tuple[str, int]:
    temporary = destination.with_suffix(".uploading")
    digest = hashlib.sha256()
    total = 0
    header = bytearray()
    try:
        with temporary.open("wb") as stream:
            while block := await file.read(UPLOAD_CHUNK_BYTES):
                total += len(block)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "code": "upload_too_large",
                            "message": f"Dung lượng PDF tối đa là {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                        },
                    )
                if len(header) < 1024:
                    header.extend(block[: 1024 - len(header)])
                digest.update(block)
                stream.write(block)
        if total == 0 or b"%PDF-" not in header:
            raise HTTPException(
                status_code=415,
                detail={
                    "code": "invalid_pdf",
                    "message": "File tải lên không có định dạng PDF hợp lệ.",
                },
            )
        temporary.replace(destination)
        return digest.hexdigest(), total
    except Exception:
        temporary.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise


def _job_or_http_error(error: IngestionJobError) -> HTTPException:
    code = error.code
    status_code = 404 if code == "job_not_found" else 409
    detail: dict[str, str] = {"code": code, "message": str(error)}
    if error.related_id is not None:
        detail["related_id"] = str(error.related_id)
    return HTTPException(status_code=status_code, detail=detail)


@router.post(
    "/documents",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestionJobOut,
    responses={413: {"description": "PDF vượt dung lượng tối đa"}, 415: {"description": "File không phải PDF"}, 409: {"description": "Nội dung đã tải lên"}},
)
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(..., max_length=500),
    document_number: str | None = Form(default=None, max_length=100),
    document_type: str | None = Form(None, max_length=100),
    effective_from: date | None = Form(None),
    effective_to: date | None = Form(None),
    amends: str | None = Form(None, max_length=2000),
    replaces: str | None = Form(None, max_length=2000),
    actor: CurrentUser = Depends(require_admin),
) -> IngestionJob:
    filename = _safe_filename(file.filename)
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=415,
            detail={"code": "invalid_file_extension", "message": "Chỉ nhận file PDF."},
        )
    clean_title = title.strip()
    if not clean_title:
        raise HTTPException(
            status_code=422,
            detail={"code": "title_required", "message": "Tên tài liệu không được để trống."},
        )
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "upload_too_large",
                "message": f"Dung lượng PDF tối đa là {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            },
        )
    clean_number = (document_number or "").strip() or None

    if effective_from and effective_to and effective_to < effective_from:
        raise HTTPException(422, detail={"code": "invalid_effective_range"})

    def references(raw):
        values = list(dict.fromkeys(s.strip() for s in (raw or "").split(",") if s.strip()))
        if any(len(v) > 100 or v.casefold() == (clean_number or "").casefold() for v in values):
            raise HTTPException(422, detail={"code": "invalid_document_relation"})
        return values

    validity = dict(document_type=(document_type or "").strip() or None,
                    effective_from=effective_from, effective_to=effective_to,
                    amends=references(amends), replaces=references(replaces))
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    upload_id = uuid4()
    destination = UPLOAD_DIR / f"{upload_id}.pdf"
    source_hash, file_size = await _save_pdf(file, destination)
    object_key = None
    try:
        object_key = await asyncio.to_thread(store_source, destination, upload_id, source_hash)
        job = await asyncio.to_thread(create_ingestion_job,
            title=clean_title,
            document_number=clean_number, validity=validity,
            source_filename=filename,
            stored_path=destination,
            source_sha256=source_hash,
            file_size_bytes=file_size,
            source_object_key=object_key,
            created_by=actor.id,
        )
    except IngestionJobError as exc:
        destination.unlink(missing_ok=True)
        if object_key:
            try:
                await asyncio.to_thread(remove_source, object_key)
            except Exception:
                event("storage.orphan_cleanup_required", upload_id=str(upload_id))
        raise _job_or_http_error(exc) from exc
    except Exception as exc:
        destination.unlink(missing_ok=True)
        if object_key:
            try:
                await asyncio.to_thread(remove_source, object_key)
            except Exception:
                event("storage.orphan_cleanup_required", upload_id=str(upload_id))
        raise HTTPException(503, detail={"code": "upload_unavailable"}) from exc
    if object_key:
        destination.unlink(missing_ok=True)
    event("ingestion.enqueued", job_id=str(job.id))
    await asyncio.to_thread(dispatch_worker)
    return job


@router.get("/ingestion-jobs", response_model=list[IngestionJobOut])
def get_ingestion_jobs(
    limit: int = Query(default=50, ge=1, le=100),
) -> list[IngestionJob]:
    return list_ingestion_jobs(limit=limit)


@router.get("/ingestion-jobs/{job_id}", response_model=IngestionJobOut)
def get_ingestion_job_route(job_id: UUID) -> IngestionJob:
    try:
        return get_ingestion_job(job_id)
    except IngestionJobError as exc:
        raise _job_or_http_error(exc) from exc


@router.post(
    "/ingestion-jobs/{job_id}/retry",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestionJobOut,
)
def retry_ingestion_job_route(job_id: UUID, actor: CurrentUser = Depends(require_admin)) -> IngestionJob:
    try:
        job = retry_ingestion_job(job_id, actor_id=actor.id)
        dispatch_worker()
        return job
    except IngestionJobError as exc:
        raise _job_or_http_error(exc) from exc
