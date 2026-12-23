"""Real PostgreSQL/Qdrant tests. Only run against an explicitly selected test DB."""
import hashlib
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app import turns
from app.answering import AnswerResult
from app.auth import CurrentUser, get_current_user
from app.chat_api import ChatMessageRequest
from app.conversation_store import ConversationStore, SessionNotFoundError
from app.database import engine
from app.ingestion.indexing import audit_document_index, index_chunks
from app.ingestion.jobs import (LeaseLostError, attach_document_to_job, claim_next_job,
    complete_ingestion_job, create_ingestion_job, update_job_progress)
from app.main import app
from app.models import AuditEvent, ChatTurnRequest, IngestionJob, LegalChunk, LegalDocument, UserProfile


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "explicit TEST_DATABASE_URL is required")
class PlatformIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if engine.url != make_url(os.environ["TEST_DATABASE_URL"]):
            raise RuntimeError("DATABASE_URL must exactly match TEST_DATABASE_URL")
        if engine.url.database != "vietlaw_test":
            raise RuntimeError("Integration tests require the disposable vietlaw_test database")

    def setUp(self):
        self.a, self.b, self.admin = uuid4(), uuid4(), uuid4()
        self.ids = [self.a, self.b, self.admin]
        self.documents = []
        with Session(engine) as db, db.begin():
            for user_id in self.ids:
                db.add(UserProfile(id=user_id, email=f"{user_id}@example.test", role="admin" if user_id == self.admin else "user", is_active=True))
        self.store = ConversationStore(owner_id=self.a)
        self.other = ConversationStore(owner_id=self.b)
        self.client = TestClient(app)
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(self.a, "a@example.test", "user")

    def tearDown(self):
        app.dependency_overrides.clear()
        self.client.close()
        with Session(engine) as db, db.begin():
            from app.models import ConversationSession
            db.execute(delete(ConversationSession).where(ConversationSession.owner_id.in_(self.ids)))
            db.execute(delete(ChatTurnRequest).where(ChatTurnRequest.owner_id.in_(self.ids)))
            db.execute(delete(IngestionJob).where(IngestionJob.created_by.in_(self.ids)))
            db.execute(delete(AuditEvent).where(AuditEvent.actor_id.in_(self.ids)))
            if self.documents:
                db.execute(delete(LegalDocument).where(LegalDocument.id.in_(self.documents)))
            db.execute(delete(UserProfile).where(UserProfile.id.in_(self.ids)))

    def test_owner_filters_every_store_entrypoint(self):
        session = self.store.create_session("private")
        message = self.store.append_message(session.id, "user", "private content")
        self.assertEqual(self.other.list_sessions(), ())
        for operation in (
            lambda: self.other.get_session(session.id),
            lambda: self.other.list_messages(session.id),
            lambda: self.other.list_facts(session.id),
            lambda: self.other.build_memory_context(session.id, "question"),
            lambda: self.other.set_summary(session.id, "changed"),
            lambda: self.other.append_message(session.id, "user", "changed"),
            lambda: self.other.record_user_fact(session.id, message.id, "name", "changed"),
            lambda: self.other.delete_session(session.id),
        ):
            with self.assertRaises(SessionNotFoundError):
                operation()
        self.assertEqual(len(self.store.list_messages(session.id)), 1)

    def test_legacy_sessions_are_not_assigned_to_a_new_user(self):
        legacy = ConversationStore()
        session = legacy.create_session("legacy")
        try:
            with self.assertRaises(SessionNotFoundError):
                self.store.get_session(session.id)
            self.assertEqual(self.store.list_sessions(), ())
        finally:
            legacy.delete_session(session.id)

    def test_signup_metadata_cannot_promote_and_disabled_profile_rejects_existing_token(self):
        user_id = uuid4()
        self.ids.append(user_id)
        app.dependency_overrides.clear()
        claims = {"sub": str(user_id), "email": "new@example.test", "user_metadata": {"role": "admin"}, "app_metadata": {"role": "admin"}}
        with patch.dict(os.environ, {"AUTH_MODE": "supabase"}), patch("app.auth.verify_token", return_value=claims):
            response = self.client.get("/me", headers={"Authorization": "Bearer test-verified-token"})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["role"], "user")
            with Session(engine) as db, db.begin():
                db.get(UserProfile, user_id).is_active = False
            disabled = self.client.get("/me", headers={"Authorization": "Bearer test-verified-token"})
            self.assertEqual(disabled.status_code, 403)

    def test_http_replay_does_not_call_model_twice_and_status_is_private(self):
        session = self.store.create_session()
        key = str(uuid4())
        body = {"content": "Điều 1 quy định gì?", "expected_revision": 0, "client_request_id": key}
        answer = AnswerResult(status="insufficient_evidence", answer="Chưa đủ evidence.", citations=(), evidence_status="empty", model="test-model", prompt_tokens=10, completion_tokens=5)
        with patch("app.chat_api.answer_question", return_value=answer) as model:
            first = self.client.post(f"/sessions/{session.id}/messages", json=body)
            second = self.client.post(f"/sessions/{session.id}/messages", json=body)
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.json(), second.json())
            self.assertEqual(model.call_count, 1)
            self.assertEqual(len(self.store.list_messages(session.id)), 2)
            conflict = self.client.post(f"/sessions/{session.id}/messages", json={**body, "content": "different"})
            self.assertEqual(conflict.status_code, 409)
        status = self.client.get(f"/sessions/{session.id}/requests/{key}")
        self.assertEqual(status.json()["status"], "completed")
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(self.b, "b@example.test", "admin")
        self.assertEqual(self.client.get(f"/sessions/{session.id}/messages").status_code, 404)
        self.assertEqual(self.client.get(f"/sessions/{session.id}/requests/{key}").status_code, 404)

    def test_streamed_provider_error_is_traced_and_replay_keeps_failure(self):
        session = self.store.create_session()
        key = str(uuid4())
        body = {"content": "Điều 1?", "expected_revision": 0, "client_request_id": key}
        answer = AnswerResult(status="provider_error", answer=None, citations=(), evidence_status="ready", model="test", error_code="provider_request_failed")
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from opentelemetry.trace import StatusCode
        provider, exporter = TracerProvider(), InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        with patch("app.chat_api.answer_question", return_value=answer) as model, patch("app.observability.trace.get_tracer", return_value=provider.get_tracer("test")):
            first = self.client.post(f"/sessions/{session.id}/messages/stream", json=body)
            second = self.client.post(f"/sessions/{session.id}/messages/stream", json=body)
        self.assertEqual(first.status_code, 200)
        self.assertIn('"status":"provider_error"', first.text)
        self.assertIn('"status":"provider_error"', second.text)
        self.assertEqual(model.call_count, 1)
        self.assertTrue(any(span.name == "chat.turn" and span.status.status_code == StatusCode.ERROR for span in exporter.get_finished_spans()))
        provider.shutdown()

    def test_admission_rolls_back_reservation_and_rejects_stale_revision(self):
        session = self.store.create_session()
        payload = ChatMessageRequest(content="question", expected_revision=0, client_request_id=uuid4())
        with patch.object(ConversationStore, "append_in_transaction", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                turns.admit(engine, self.a, session.id, payload)
        admitted = turns.admit(engine, self.a, session.id, payload)
        self.assertEqual(self.store.list_messages(session.id)[0].turn_id, admitted.turn_id)
        with self.assertRaises(HTTPException) as error:
            turns.admit(engine, self.a, session.id, payload.model_copy(update={"client_request_id": uuid4()}))
        self.assertEqual(error.exception.detail["code"], "session_revision_conflict")

    def test_finish_failure_rolls_back_assistant_and_replays_error(self):
        from sqlalchemy.exc import SQLAlchemyError

        session = self.store.create_session()
        url = f"/sessions/{session.id}/messages"
        body = {"content": "Điều 1?", "expected_revision": 0, "client_request_id": str(uuid4())}
        answer = AnswerResult("insufficient_evidence", "Chưa đủ.", (), "empty", "test", 10, 5)
        finish = turns.finish_in_transaction

        def fail_success(db, turn_id, response, code):
            if code == 200:
                raise SQLAlchemyError("simulated failure")
            return finish(db, turn_id, response, code)

        with patch("app.chat_api.answer_question", return_value=answer) as model, \
                patch.object(turns, "finish_in_transaction", side_effect=fail_success):
            first = self.client.post(url, json=body)
            replay = self.client.post(url, json=body)
        self.assertEqual(first.status_code, 503)
        self.assertEqual(first.json()["detail"]["code"], "storage_write_failed")
        self.assertEqual(first.json(), replay.json())
        self.assertEqual(model.call_count, 1)
        self.assertEqual(self.store.get_session(session.id).revision, 1)
        self.assertEqual([m.role for m in self.store.list_messages(session.id)], ["user"])

    def test_disconnect_while_saving_retries_without_regenerating(self):
        from sqlalchemy.exc import DBAPIError

        session = self.store.create_session()
        url = f"/sessions/{session.id}/messages"
        body = {"content": "Điều 1?", "expected_revision": 0, "client_request_id": str(uuid4())}
        answer = AnswerResult("insufficient_evidence", "Chưa đủ.", (), "empty", "test", 10, 5)
        finish = turns.finish_in_transaction
        attempts = 0

        def disconnect_once(*args):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise DBAPIError(None, None, Exception(), connection_invalidated=True)
            return finish(*args)

        with patch("app.chat_api.answer_question", return_value=answer) as model, \
                patch.object(turns, "finish_in_transaction", side_effect=disconnect_once):
            first = self.client.post(url, json=body)
            replay = self.client.post(url, json=body)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), replay.json())
        self.assertEqual(model.call_count, 1)
        self.assertEqual(attempts, 2)
        self.assertEqual(len(self.store.list_messages(session.id)), 2)

    def test_filter_shared_across_workers_only_within_turn_and_day(self):
        from contextvars import copy_context
        from app.validity import document_filter, turn_filters

        day = datetime.now(timezone.utc).date()
        with patch("app.validity._load_filter", return_value=None) as load:
            with turn_filters(), ThreadPoolExecutor(2) as pool:
                jobs = [pool.submit(copy_context().run, document_filter, day) for _ in range(2)]
                self.assertEqual([job.result() for job in jobs], [None, None])
                self.assertEqual(load.call_count, 1)
                document_filter(day + timedelta(days=1))
            with turn_filters():
                document_filter(day)
            self.assertEqual(load.call_count, 3)

    def test_only_invalidated_connection_retries_once(self):
        from sqlalchemy.exc import DBAPIError
        from app.database import retry_disconnect
        from unittest.mock import Mock

        for invalidated in (True, False):
            error = DBAPIError(None, None, Exception(), connection_invalidated=invalidated)
            operation = Mock(side_effect=error)
            with self.assertRaises(DBAPIError):
                retry_disconnect(operation)()
            self.assertEqual(operation.call_count, 2 if invalidated else 1)

    def test_concurrent_duplicate_admission_reserves_once(self):
        session = self.store.create_session()
        payload = ChatMessageRequest(content="question", expected_revision=0, client_request_id=uuid4())
        def run():
            try:
                return turns.admit(engine, self.a, session.id, payload)
            except HTTPException as error:
                return error.status_code
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: run(), range(2)))
        self.assertEqual(sum(isinstance(result, turns.Admission) for result in results), 1)
        self.assertIn(409, results)
        with Session(engine) as db:
            self.assertEqual(len(list(db.scalars(select(ChatTurnRequest).where(ChatTurnRequest.owner_id == self.a)))), 1)

    def test_deleting_session_scrubs_private_content_without_resetting_quota(self):
        session = self.store.create_session()
        payload = ChatMessageRequest(content="private-sentinel", expected_revision=0, client_request_id=uuid4())
        admitted = turns.admit(engine, self.a, session.id, payload)
        turns.finish(engine, admitted.turn_id, {"answer": "private-sentinel", "prompt_tokens": 12, "completion_tokens": 8}, 200)
        self.store.delete_session(session.id)
        with Session(engine) as db:
            row = db.get(ChatTurnRequest, admitted.turn_id)
            self.assertIsNone(row.session_id)
            self.assertNotIn("private-sentinel", str(row.response))
            self.assertEqual(row.reserved_tokens, 20)
        another = self.store.create_session()
        with patch.dict(os.environ, {"CHAT_REQUESTS_PER_DAY": "1"}):
            with self.assertRaises(HTTPException) as error:
                turns.admit(engine, self.a, another.id, payload)
            self.assertEqual(error.exception.detail["code"], "daily_quota_exceeded")

    def test_quotas_are_shared_and_abandoned_turn_is_not_reexecuted(self):
        a, b = self.store.create_session(), self.other.create_session()
        request = ChatMessageRequest(content="question", expected_revision=0, client_request_id=uuid4())
        with patch.dict(os.environ, {"GLOBAL_CHAT_REQUESTS_PER_DAY": "1"}):
            admitted = turns.admit(engine, self.a, a.id, request)
            with self.assertRaises(HTTPException) as error:
                turns.admit(engine, self.b, b.id, request)
            self.assertEqual(error.exception.detail["code"], "global_budget_exhausted")
        with Session(engine) as db, db.begin():
            row = db.get(ChatTurnRequest, admitted.turn_id)
            reserved = row.reserved_tokens
            row.expires_at = datetime.now(timezone.utc)-timedelta(seconds=1)
        self.assertEqual(turns.expire_abandoned(engine), 1)
        replay = turns.admit(engine, self.a, a.id, request)
        self.assertEqual(replay.http_status, 503)
        with Session(engine) as db:
            self.assertEqual(db.get(ChatTurnRequest, admitted.turn_id).reserved_tokens, reserved)

    def test_last_admin_is_protected_and_role_change_is_audited(self):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(self.admin, "admin@example.test", "admin")
        # A reused test DB can contain the local admin from a container smoke run.
        # Give this global-count invariant its own real tables without changing others.
        schema = "test_last_admin_" + uuid4().hex
        isolated = engine.execution_options(schema_translate_map={None: schema})
        with engine.begin() as connection:
            connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        try:
            UserProfile.__table__.create(isolated)
            AuditEvent.__table__.create(isolated)
            with Session(isolated) as db, db.begin():
                db.add(UserProfile(id=self.admin, email="admin@example.test", role="admin", is_active=True))
                db.add(UserProfile(id=self.b, email="user@example.test", role="user", is_active=True))
            with patch("app.admin_api.engine", isolated):
                blocked = self.client.patch(f"/admin/users/{self.admin}", json={"is_active": False})
                self.assertEqual(blocked.status_code, 409, blocked.text)
                changed = self.client.patch(f"/admin/users/{self.b}", json={"role": "admin"})
                self.assertEqual(changed.status_code, 200, changed.text)
                allowed = self.client.patch(f"/admin/users/{self.admin}", json={"is_active": False})
                self.assertEqual(allowed.status_code, 200, allowed.text)
            with Session(isolated) as db:
                self.assertIsNotNone(db.scalar(select(AuditEvent).where(AuditEvent.actor_id == self.admin, AuditEvent.target_id == str(self.b))))
        finally:
            with engine.begin() as connection:
                connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))

    def test_source_preview_only_exposes_ready_corpus_children(self):
        document_id, parent_id, child_id = uuid4(), uuid4(), uuid4()
        self.documents.append(document_id)
        with Session(engine) as db, db.begin():
            db.add(LegalDocument(id=document_id, title="Preview fixture", source_filename="fixture.pdf", source_sha256=uuid4().hex*2, ingestion_status="indexing"))
            db.flush()
            db.add(LegalChunk(id=parent_id, document_id=document_id, sequence=0, content="Article"))
            db.flush()
            db.add(LegalChunk(id=child_id, document_id=document_id, parent_id=parent_id, sequence=1, content="Verified source text"))
        self.assertEqual(self.client.get(f"/evidence/{child_id}").status_code, 404)
        with Session(engine) as db, db.begin():
            db.get(LegalDocument, document_id).ingestion_status = "ready"
        self.assertEqual(self.client.get(f"/evidence/{child_id}").json()["text"], "Verified source text")
        self.assertEqual(self.client.get(f"/evidence/{parent_id}").status_code, 404)

    def test_expired_lease_cannot_publish_or_update_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"source.pdf"
            path.write_bytes(b"%PDF-test")
            job = create_ingestion_job(title="test", document_number=None, source_filename="source.pdf", stored_path=path,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), file_size_bytes=9, created_by=self.admin)
            first = claim_next_job()
            self.assertEqual(first.id, job.id)
            with Session(engine) as db, db.begin():
                db.get(IngestionJob, job.id).lease_expires_at = datetime.now(timezone.utc)-timedelta(seconds=1)
            second = claim_next_job()
            self.assertNotEqual(first.lease_token, second.lease_token)
            with self.assertRaises(LeaseLostError):
                update_job_progress(job.id, lease_token=first.lease_token)
            with self.assertRaises(LeaseLostError):
                complete_ingestion_job(job.id, uuid4(), lease_token=first.lease_token)
            update_job_progress(job.id, stage="indexing", lease_token=second.lease_token)

    def test_rls_hides_profiles_from_direct_browser_database_role(self):
        role = f"test_browser_{uuid4().hex}"
        with engine.begin() as connection:
            connection.execute(text(f'CREATE ROLE "{role}" NOLOGIN'))
            connection.execute(text(f'GRANT USAGE ON SCHEMA public TO "{role}"'))
            connection.execute(text(f'GRANT SELECT ON user_profiles TO "{role}"'))
            connection.execute(text(f'SET LOCAL ROLE "{role}"'))
            self.assertEqual(connection.execute(text("SELECT count(*) FROM user_profiles")).scalar(), 0)
            connection.execute(text("RESET ROLE"))
            connection.execute(text(f'REVOKE SELECT ON user_profiles FROM "{role}"'))
            connection.execute(text(f'REVOKE USAGE ON SCHEMA public FROM "{role}"'))
            connection.execute(text(f'DROP ROLE "{role}"'))

    @unittest.skipUnless(os.getenv("TEST_QDRANT_URL"), "explicit TEST_QDRANT_URL required")
    def test_real_index_audit_rejects_tampered_provenance(self):
        document_id, parent_id, child_id = uuid4(), uuid4(), uuid4()
        self.documents.append(document_id)
        with Session(engine) as db, db.begin():
            db.add(LegalDocument(id=document_id, title="Synthetic test", source_filename="test.pdf", source_sha256=uuid4().hex*2, ingestion_status="indexing"))
            db.flush()
            db.add(LegalChunk(id=parent_id, document_id=document_id, sequence=0, citation_label="Điều 1", content="Điều 1. Nội dung thử nghiệm."))
            db.flush()
            db.add(LegalChunk(id=child_id, parent_id=parent_id, document_id=document_id, sequence=1, citation_label="Khoản 1", content="Nội dung thử nghiệm."))
        from app.embedding import EMBEDDING_DIMENSIONS
        from app.vector_store import get_qdrant_client, QDRANT_COLLECTION
        with patch.dict(os.environ, {"QDRANT_URL": os.environ["TEST_QDRANT_URL"]}), patch("app.ingestion.indexing.embed_texts", side_effect=lambda texts: [[1.0]+[0.0]*(EMBEDDING_DIMENSIONS-1) for _ in texts]):
            index_chunks(document_id=document_id)
            audit_document_index(document_id)
            client = get_qdrant_client()
            try:
                client.set_payload(collection_name=QDRANT_COLLECTION, payload={"embedding_input_sha256": "tampered"}, points=[str(child_id)], wait=True)
                with self.assertRaisesRegex(RuntimeError, "index_payload_mismatch"):
                    audit_document_index(document_id)
            finally:
                client.delete(collection_name=QDRANT_COLLECTION, points_selector=[str(child_id)], wait=True)
                client.close()


if __name__ == "__main__":
    unittest.main()
