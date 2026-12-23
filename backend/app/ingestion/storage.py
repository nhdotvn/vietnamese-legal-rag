"""Private durable source objects; local adapter remains available for development."""

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import httpx

from app.config import get_settings
from app.observability import traced


def _headers():
    secret = os.getenv("SUPABASE_SECRET_KEY")
    if not secret or not get_settings().supabase_url:
        raise RuntimeError("storage_not_configured")
    return {"apikey": secret, "Authorization": f"Bearer {secret}"}


def _url(key):
    settings = get_settings()
    if not key.startswith("sources/") or ".." in key.split("/"):
        raise ValueError("invalid_object_key")
    return f"{settings.supabase_url}/storage/v1/object/{quote(settings.storage_bucket, safe='')}/{quote(key, safe='/')}"


@traced("storage.upload")
def store_source(path: Path, upload_id, sha256: str) -> str | None:
    if get_settings().storage_backend == "local":
        return None
    key = f"sources/{upload_id}/{sha256}.pdf"
    with httpx.Client(timeout=30) as client, path.open("rb") as stream:
        response = client.post(_url(key), headers={**_headers(), "Content-Type": "application/pdf", "x-upsert": "false"}, content=stream)
    if not response.is_success:
        raise RuntimeError("source_upload_failed")
    return key


def remove_source(key: str) -> None:
    with httpx.Client(timeout=10) as client:
        response = client.delete(_url(key), headers=_headers())
    if not response.is_success and response.status_code != 404:
        raise RuntimeError("source_cleanup_failed")


@contextmanager
def source_file(job):
    key = getattr(job, "source_object_key", None)
    if not key:
        yield Path(job.stored_path)
        return
    maximum = int(os.getenv("MAX_PDF_UPLOAD_BYTES", str(20*1024*1024)))
    with tempfile.TemporaryDirectory(prefix="vietlaw-source-") as folder:
        destination = Path(folder) / "source.pdf"
        with httpx.Client(timeout=30) as client:
            with client.stream("GET", _url(key), headers=_headers()) as response:
                if not response.is_success:
                    raise RuntimeError("source_download_failed")
                total = 0
                with destination.open("wb") as stream:
                    for block in response.iter_bytes():
                        total += len(block)
                        if total > maximum:
                            raise ValueError("stored_source_too_large")
                        stream.write(block)
        yield destination
