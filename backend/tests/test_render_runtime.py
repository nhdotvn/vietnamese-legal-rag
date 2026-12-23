"""Render authentication boundaries and worker handoff behavior."""
import json
import logging
import os
import signal
import threading
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.config import get_settings, validate_settings
from app.ingestion import worker
from app.ingestion.dispatch import dispatch_worker
from app.main import app
from app.observability import JsonFormatter
from scripts import migrate


class RenderRuntimeTest(unittest.TestCase):
    def test_render_rejects_unsafe_auth_storage_and_plaintext_dependencies(self):
        safe = {"RENDER": "true", "AUTH_MODE": "supabase", "STORAGE_BACKEND": "supabase",
                "SUPABASE_URL": "https://project.test", "QDRANT_URL": "https://qdrant.test"}
        for change in ({"AUTH_MODE": "disabled"}, {"STORAGE_BACKEND": "local"},
                       {"SUPABASE_URL": "http://project.test"}, {"QDRANT_URL": "http://qdrant.test"}):
            with self.subTest(change=change), patch.dict(os.environ, {**safe, **change}):
                with self.assertRaises(RuntimeError):
                    validate_settings()
        with patch.dict(os.environ, safe):
            validate_settings()

    def test_disabled_auth_cannot_bypass_render_startup_validation(self):
        with patch.dict(os.environ, {"RENDER": "true", "AUTH_MODE": "disabled"}), patch("app.auth.Session") as db:
            response = TestClient(app).get("/sessions")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["code"], "unsafe_auth_configuration")
        db.assert_not_called()

    def test_render_never_dispatches_cloud_run_even_with_stale_gcp_settings(self):
        environment = {"RENDER": "true", "GOOGLE_CLOUD_PROJECT": "old-project",
                       "CLOUD_RUN_REGION": "old-region", "INGESTION_CLOUD_RUN_JOB": "old-job"}
        with patch.dict(os.environ, environment), patch("google.auth.default") as auth:
            self.assertFalse(dispatch_worker())
        auth.assert_not_called()

    def test_settings_and_logs_use_render_commit_without_explicit_version(self):
        with patch.dict(os.environ, {"APP_VERSION": "", "RENDER_GIT_COMMIT": "a" * 40}):
            self.assertEqual(get_settings().app_version, "a" * 40)
            record = logging.LogRecord("test", logging.INFO, "", 0, "event", (), None)
            self.assertEqual(json.loads(JsonFormatter().format(record))["app_version"], "a" * 40)


class WorkerHandoffTest(unittest.TestCase):
    def test_long_running_replacement_waits_for_old_worker_lock(self):
        connection = MagicMock()
        connection.execute.return_value.scalar.side_effect = [False, True]
        stopping = threading.Event()
        def no_job():
            stopping.set()
            return None
        with patch.object(worker, "engine") as database, patch.object(worker, "claim_next_job", side_effect=no_job) as claim, patch.object(worker.time, "sleep") as sleep:
            database.connect.return_value.__enter__.return_value = connection
            self.assertEqual(worker.run_worker(stop_requested=stopping.is_set, poll_seconds=0.01), 0)
        self.assertEqual(connection.execute.return_value.scalar.call_count, 2)
        claim.assert_called_once()
        self.assertEqual(str(connection.execute.call_args.args[0]), "SELECT pg_advisory_unlock(9348514)")
        self.assertEqual(sleep.call_count, 2)

    def test_finite_drain_exits_when_another_worker_holds_lock(self):
        connection = MagicMock()
        connection.execute.return_value.scalar.return_value = False
        with patch.object(worker, "engine") as database, patch.object(worker, "claim_next_job") as claim:
            database.connect.return_value.__enter__.return_value = connection
            self.assertEqual(worker.run_worker(drain=True), 0)
        claim.assert_not_called()
        connection.execute.assert_called_once()

    def test_sigterm_requests_graceful_stop_and_restores_handlers(self):
        handlers = {}
        def install(signum, handler):
            handlers[signum] = handler
            return signal.SIG_DFL
        def execute(**kwargs):
            self.assertFalse(kwargs["stop_requested"]())
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            self.assertTrue(kwargs["stop_requested"]())
            return 0
        with patch("sys.argv", ["worker"]), patch.object(worker, "configure"), patch.object(worker, "validate_settings"), patch.object(worker.signal, "signal", side_effect=install), patch.object(worker, "run_worker", side_effect=execute), patch.object(worker, "flush") as flush:
            worker.main()
        self.assertEqual(handlers[signal.SIGTERM], signal.SIG_DFL)
        self.assertEqual(handlers[signal.SIGINT], signal.SIG_DFL)
        flush.assert_called_once_with(1000)


class MigrationSerializationTest(unittest.TestCase):
    def test_migration_waits_for_lock_before_upgrade_and_index_bootstrap(self):
        connection = MagicMock()
        connection.execute.return_value.scalar.side_effect = [False, True]
        with patch.object(migrate, "engine") as database, patch.object(migrate, "configure"), patch.object(migrate, "validate_settings"), patch.object(migrate, "flush"), patch.object(migrate.time, "sleep") as sleep, patch.object(migrate.command, "upgrade") as upgrade, patch.object(migrate, "get_qdrant_client") as client, patch.object(migrate, "ensure_collection") as ensure:
            database.connect.return_value.__enter__.return_value = connection
            migrate.main()
        sleep.assert_called_once_with(1)
        upgrade.assert_called_once()
        ensure.assert_called_once_with(client.return_value)
        client.return_value.close.assert_called_once()
        self.assertEqual(str(connection.execute.call_args.args[0]), "SELECT pg_advisory_unlock(9348515)")

    def test_failed_upgrade_releases_lock_without_initializing_index(self):
        connection = MagicMock()
        connection.execute.return_value.scalar.return_value = True
        with patch.object(migrate, "engine") as database, patch.object(migrate, "configure"), patch.object(migrate, "validate_settings"), patch.object(migrate, "flush"), patch.object(migrate.command, "upgrade", side_effect=RuntimeError("synthetic_migration_failure")), patch.object(migrate, "get_qdrant_client") as client:
            database.connect.return_value.__enter__.return_value = connection
            with self.assertRaisesRegex(RuntimeError, "synthetic_migration_failure"):
                migrate.main()
        client.assert_not_called()
        self.assertEqual(str(connection.execute.call_args.args[0]), "SELECT pg_advisory_unlock(9348515)")

    def test_lock_timeout_does_not_run_migrations(self):
        connection = MagicMock()
        connection.execute.return_value.scalar.return_value = False
        with patch.object(migrate, "engine") as database, patch.object(migrate, "configure"), patch.object(migrate, "validate_settings"), patch.object(migrate, "flush"), patch.object(migrate.time, "monotonic", side_effect=[0, 181]), patch.object(migrate.command, "upgrade") as upgrade:
            database.connect.return_value.__enter__.return_value = connection
            with self.assertRaisesRegex(RuntimeError, "migration_lock_timeout"):
                migrate.main()
        upgrade.assert_not_called()
        connection.execute.assert_called_once()
