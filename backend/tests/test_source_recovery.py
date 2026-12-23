"""Source recovery against the explicitly selected disposable PostgreSQL database."""
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from pypdf import PdfWriter
from sqlalchemy import delete, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.database import engine
from app.ingestion.storage import source_file
from app.models import AuditEvent, IngestionJob, LegalDocument, UserProfile
from scripts import archive_sources


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "explicit TEST_DATABASE_URL is required")
class SourceRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if engine.url != make_url(os.environ["TEST_DATABASE_URL"]) or engine.url.database != "vietlaw_test":
            raise RuntimeError("Source tests require matching URLs for disposable vietlaw_test")

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.actor, self.document = uuid4(), uuid4()
        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.add_metadata({"/Title": uuid4().hex})
        stream = io.BytesIO()
        writer.write(stream)
        self.payload = stream.getvalue()
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.original = self.root / "original.pdf"
        self.original.write_bytes(self.payload)
        self.addCleanup(self.cleanup_database)
        with Session(engine) as db, db.begin():
            db.add(UserProfile(id=self.actor, email="archive@example.test", role="admin", is_active=True))
            db.add(LegalDocument(id=self.document, title="Synthetic recovery", source_filename="original.pdf",
                                 source_sha256=self.digest, ingestion_status="ready"))
        uploads = patch.object(archive_sources, "UPLOAD_DIR", self.root / "uploads")
        uploads.start()
        self.addCleanup(uploads.stop)
        environment = patch.dict(os.environ, {"STORAGE_BACKEND": "local"})
        environment.start()
        self.addCleanup(environment.stop)

    def cleanup_database(self):
        with Session(engine) as db, db.begin():
            db.execute(delete(AuditEvent).where(AuditEvent.actor_id == self.actor))
            db.execute(delete(IngestionJob).where(IngestionJob.source_sha256 == self.digest))
            db.execute(delete(LegalDocument).where(LegalDocument.id == self.document))
            db.execute(delete(UserProfile).where(UserProfile.id == self.actor))

    def job(self):
        with Session(engine) as db:
            return db.scalar(select(IngestionJob).where(IngestionJob.source_sha256 == self.digest))

    def test_archive_backup_and_restore_after_original_source_loss(self):
        archive_sources.attach(self.document, self.original, self.actor)
        old_job = self.job()
        output = self.root / "backup"
        archive_sources.backup(output)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        entry = next(item for item in manifest["sources"] if item["document_id"] == str(self.document))
        saved = output / entry["file"]
        self.assertEqual(entry["sha256"], self.digest)
        self.assertEqual(saved.read_bytes(), self.payload)
        self.original.unlink()
        Path(old_job.stored_path).unlink()
        archive_sources.attach(self.document, saved, self.actor, replace=True)
        restored = self.job()
        self.assertEqual(restored.id, old_job.id)
        self.assertEqual(restored.document_id, self.document)
        self.assertEqual(restored.status, "ready")
        with source_file(restored) as path:
            self.assertEqual(path.read_bytes(), self.payload)

    def test_attach_rejects_wrong_hash_and_inactive_admin(self):
        wrong = self.root / "wrong.pdf"
        wrong.write_bytes(self.payload + b"tampered")
        with self.assertRaisesRegex(ValueError, "source_does_not_match_ready_document"):
            archive_sources.attach(self.document, wrong, self.actor)
        self.assertIsNone(self.job())
        with Session(engine) as db, db.begin():
            db.get(UserProfile, self.actor).is_active = False
        with self.assertRaisesRegex(ValueError, "active_admin_required"):
            archive_sources.attach(self.document, self.original, self.actor)
        self.assertIsNone(self.job())

    def test_backup_refuses_ready_document_without_archived_source(self):
        with self.assertRaisesRegex(ValueError, "archive_all_legacy_sources_before_backup"):
            archive_sources.backup(self.root / "missing")
        self.assertFalse((self.root / "missing").exists())

    def test_backup_rejects_corrupted_source_and_existing_destination(self):
        archive_sources.attach(self.document, self.original, self.actor)
        Path(self.job().stored_path).write_bytes(b"corrupt")
        output = self.root / "corrupted"
        with self.assertRaisesRegex(ValueError, "source_hash_mismatch"):
            archive_sources.backup(output)
        self.assertFalse((output / "manifest.json").exists())
        with self.assertRaisesRegex(ValueError, "backup_destination_must_be_new"):
            archive_sources.backup(self.root)
