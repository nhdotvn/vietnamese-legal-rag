import hashlib
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app.ingestion.indexing import IndexingResult
from app.ingestion.jobs import IngestionJobError
from app.ingestion.service import IngestionResult
from app.ingestion.worker import process_job
from app.main import app
from app.auth import CurrentUser, get_current_user


def _job(**overrides):
    now = datetime.now(timezone.utc)
    values = {
        "id": uuid4(),
        "title": "Bộ luật mẫu",
        "document_number": "01/2026/QH16",
        "source_filename": "bo-luat.pdf",
        "source_sha256": hashlib.sha256(b"%PDF-1.7\nfixture").hexdigest(),
        "file_size_bytes": 128,
        "status": "queued",
        "stage": "queued",
        "progress_current": 0,
        "progress_total": None,
        "attempt_count": 0,
        "max_attempts": 3,
        "document_id": None,
        "error_code": None,
        "error_message": None,
        "created_at": now,
        "updated_at": now,
        "started_at": None,
        "completed_at": None,
    }
    values.update(overrides)
    return SimpleNamespace(validity_fields=dict, **values)


class IngestionApiTest(unittest.TestCase):
    def setUp(self):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(uuid4(), "admin@example.com", "admin")
        self.client = TestClient(app)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.upload_dir = Path(self.temp_dir.name)

    def tearDown(self):
        app.dependency_overrides.clear()
        self.client.close()
        self.temp_dir.cleanup()

    def test_upload_accepts_pdf_and_stores_it_under_generated_name(self):
        job = _job(source_filename="Ten van ban.pdf")
        with (
            patch("app.ingestion.api.UPLOAD_DIR", self.upload_dir),
            patch("app.ingestion.api.create_ingestion_job", return_value=job) as create_job,
        ):
            response = self.client.post(
                "/documents",
                data={"title": "  Bộ luật mẫu  ", "document_number": "  01/2026/QH16  "},
                files={"file": (r"C:\\fakepath\\Ten van ban.pdf", b"%PDF-1.7\nfixture", "application/pdf")},
            )

        self.assertEqual(response.status_code, 202)
        body = response.json()
        self.assertEqual(body["status"], "queued")
        self.assertEqual(body["source_filename"], "Ten van ban.pdf")
        kwargs = create_job.call_args.kwargs
        self.assertEqual(kwargs["title"], "Bộ luật mẫu")
        self.assertEqual(kwargs["document_number"], "01/2026/QH16")
        self.assertEqual(Path(kwargs["stored_path"]).parent, self.upload_dir)
        self.assertTrue(Path(kwargs["stored_path"]).is_file())

    def test_upload_rejects_invalid_pdf_and_removes_temporary_data(self):
        with patch("app.ingestion.api.UPLOAD_DIR", self.upload_dir):
            response = self.client.post(
                "/documents",
                data={"title": "Văn bản"},
                files={"file": ("bad.pdf", b"not a pdf", "application/pdf")},
            )

        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.json()["detail"]["code"], "invalid_pdf")
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_upload_enforces_size_limit(self):
        with (
            patch("app.ingestion.api.UPLOAD_DIR", self.upload_dir),
            patch("app.ingestion.api.MAX_UPLOAD_BYTES", 8),
        ):
            response = self.client.post(
                "/documents",
                data={"title": "Văn bản"},
                files={"file": ("large.pdf", b"%PDF-1.7 too big", "application/pdf")},
            )

        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["detail"]["code"], "upload_too_large")
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_duplicate_upload_returns_conflict_and_cleans_saved_file(self):
        with (
            patch("app.ingestion.api.UPLOAD_DIR", self.upload_dir),
            patch(
                "app.ingestion.api.create_ingestion_job",
                side_effect=IngestionJobError(
                    "duplicate_document", "Đã tồn tại", related_id=uuid4()
                ),
            ),
        ):
            response = self.client.post(
                "/documents",
                data={"title": "Văn bản"},
                files={"file": ("same.pdf", b"%PDF-1.7\nfixture", "application/pdf")},
            )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"]["code"], "duplicate_document")
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_job_status_and_retry_routes_return_persisted_contract(self):
        queued = _job()
        failed = _job(status="failed", stage="failed", error_code="ingestion_failed")
        with (
            patch("app.ingestion.api.list_ingestion_jobs", return_value=[queued]),
            patch("app.ingestion.api.get_ingestion_job", return_value=queued),
            patch("app.ingestion.api.retry_ingestion_job", return_value=queued),
        ):
            listed = self.client.get("/ingestion-jobs")
            detail = self.client.get(f"/ingestion-jobs/{queued.id}")
            retried = self.client.post(f"/ingestion-jobs/{failed.id}/retry")

        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()[0]["stage"], "queued")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["id"], str(queued.id))
        self.assertEqual(retried.status_code, 202)
        self.assertEqual(retried.json()["status"], "queued")


class IngestionWorkerTest(unittest.TestCase):
    def test_successful_job_audits_index_and_preserves_source_for_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            upload_dir = Path(folder)
            file_path = upload_dir / "generated.pdf"
            file_path.write_bytes(b"%PDF-1.7\nfixture")
            job = _job(stored_path=str(file_path))
            document_id = uuid4()
            with (
                patch("app.ingestion.worker.UPLOAD_DIR", upload_dir),
                patch(
                    "app.ingestion.worker.ingest_pdf",
                    return_value=IngestionResult(document_id, True, 1, 1),
                ) as ingest,
                patch(
                    "app.ingestion.worker.index_chunks",
                    return_value=IndexingResult(document_id, 1, 0, 1),
                ) as index_document,
                patch("app.ingestion.worker.attach_document_to_job") as attach,
                patch("app.ingestion.worker.complete_ingestion_job") as complete,
                patch("app.ingestion.worker.audit_document_index") as audit_index,
                patch("app.ingestion.worker.update_job_progress"),
            ):
                success = process_job(job)
                self.assertTrue(file_path.exists())

        self.assertTrue(success)
        self.assertEqual(ingest.call_args.kwargs["document_status"], "indexing")
        self.assertEqual(ingest.call_args.kwargs["source_filename"], "bo-luat.pdf")
        attach.assert_called_once_with(job.id, document_id)
        index_document.assert_called_once()
        complete.assert_called_once_with(job.id, document_id)
        audit_index.assert_called_once()

    def test_failed_index_is_recorded_and_upload_is_kept_for_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            upload_dir = Path(folder)
            file_path = upload_dir / "generated.pdf"
            file_path.write_bytes(b"%PDF-1.7\nfixture")
            job = _job(stored_path=str(file_path))
            with (
                patch("app.ingestion.worker.UPLOAD_DIR", upload_dir),
                patch(
                    "app.ingestion.worker.ingest_pdf",
                    return_value=IngestionResult(uuid4(), True, 1, 1),
                ),
                patch(
                    "app.ingestion.worker.index_chunks",
                    side_effect=RuntimeError("qdrant unavailable"),
                ),
                patch("app.ingestion.worker.attach_document_to_job"),
                patch("app.ingestion.worker.fail_ingestion_job") as fail,
                patch("app.ingestion.worker.update_job_progress"),
            ):
                success = process_job(job)
                self.assertTrue(file_path.exists())

        self.assertFalse(success)
        self.assertEqual(fail.call_args.kwargs["error_code"], "ingestion_failed")
        self.assertTrue(fail.call_args.kwargs["retryable"])
