import io
import json
import logging
import os
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import jwt
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult, SpanExporter
from opentelemetry.trace import StatusCode, use_span

from app.auth import CurrentUser, get_current_user, verify_token
from app.config import get_settings, validate_settings
from app.main import app
from app.observability import JsonFormatter, bind_context, deadline, operation, remaining_timeout


class AuthenticationTest(unittest.TestCase):
    def tearDown(self):
        app.dependency_overrides.clear()

    def test_missing_identity_cannot_access_chat_or_upload(self):
        with patch.dict(os.environ, {"AUTH_MODE": "supabase"}):
            client = TestClient(app)
            self.assertEqual(client.get("/sessions").status_code, 401)
            self.assertEqual(client.get("/ingestion-jobs").status_code, 401)

    def test_user_cannot_access_admin_endpoints(self):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(uuid4(), "user@example.com", "user")
        client = TestClient(app)
        self.assertEqual(client.get("/admin/users").status_code, 403)
        self.assertEqual(client.get("/admin/audit-events").status_code, 403)
        self.assertEqual(client.post("/documents").status_code, 403)
        self.assertEqual(client.post(f"/ingestion-jobs/{uuid4()}/retry").status_code, 403)

    def test_real_signature_issuer_audience_and_expiry_validation(self):
        key = ec.generate_private_key(ec.SECP256R1())
        public = SimpleNamespace(key=key.public_key())
        client = Mock()
        client.get_signing_key_from_jwt.return_value = public
        claims = {"sub": str(uuid4()), "iss": "https://project.test/auth/v1", "aud": "authenticated", "exp": int(time.time())+60}
        with patch("app.auth.jwks_client", return_value=client), patch("app.auth.get_settings", return_value=replace(get_settings(), supabase_url="https://project.test")):
            encoded = jwt.encode(claims, key, algorithm="ES256", headers={"kid": "test"})
            self.assertEqual(verify_token(encoded)["sub"], claims["sub"])
            for changed in ({"exp": 1}, {"iss": "https://attacker.test"}, {"aud": "another-app"}):
                invalid = jwt.encode({**claims, **changed}, key, algorithm="ES256")
                with self.assertRaises(Exception) as error:
                    verify_token(invalid)
                self.assertEqual(error.exception.status_code, 401)
            forged = jwt.encode(claims, ec.generate_private_key(ec.SECP256R1()), algorithm="ES256")
            with self.assertRaises(Exception) as error:
                verify_token(forged)
            self.assertEqual(error.exception.status_code, 401)

    def test_cloud_refuses_disabled_authentication(self):
        with patch.dict(os.environ, {"AUTH_MODE": "disabled", "K_SERVICE": "demo", "STORAGE_BACKEND": "supabase"}):
            with self.assertRaises(RuntimeError):
                validate_settings()
            self.assertEqual(TestClient(app).get("/sessions").status_code, 503)

    def test_public_configuration_refuses_a_server_secret(self):
        with patch.dict(os.environ, {"AUTH_MODE": "supabase", "SUPABASE_PUBLISHABLE_KEY": "sb_secret_do_not_expose"}):
            response = TestClient(app).get("/auth/config")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("sb_secret_do_not_expose", response.text)

    def test_validation_error_does_not_echo_password(self):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(uuid4(), "admin@example.test", "admin")
        response = TestClient(app).post("/admin/users", json={"email": "invalid", "password": "secret"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("secret", response.text)


class HealthTest(unittest.TestCase):
    def test_liveness_has_no_dependencies(self):
        with patch("app.main.engine") as database:
            result = TestClient(app).get("/health/live")
        self.assertEqual(result.status_code, 200)
        database.connect.assert_not_called()
        self.assertIn("x-request-id", result.headers)

    def test_ready_detects_qdrant_failure_and_alias(self):
        with patch("app.main.engine"), patch("app.main.get_qdrant_client", side_effect=RuntimeError("private provider response")):
            for path in ("/health", "/health/ready"):
                response = TestClient(app).get(path)
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["detail"]["code"], "qdrant_unavailable")
                self.assertNotIn("private", response.text)


class PrivacyAndTelemetryTest(unittest.TestCase):
    def test_logs_allowlist_fields_and_drop_messages_exception_text(self):
        secret = "private-customer-question-and-token"
        record = logging.LogRecord("openai", logging.ERROR, "", 0, secret, (), (ValueError, ValueError(secret), None))
        record.fields = {"prompt": secret, "question": secret, "turn_id": "safe-turn-id"}
        value = JsonFormatter().format(record)
        self.assertNotIn(secret, value)
        self.assertEqual(json.loads(value)["exception_type"], "ValueError")
        self.assertEqual(json.loads(value)["turn_id"], "safe-turn-id")

    def test_context_is_reset_and_deadline_checked(self):
        record = logging.LogRecord("vietlaw", logging.INFO, "", 0, "event", (), None)
        with bind_context(turn_id="only-this-turn"):
            self.assertIn("only-this-turn", JsonFormatter().format(record))
        self.assertNotIn("only-this-turn", JsonFormatter().format(record))
        with deadline(-1), self.assertRaises(TimeoutError):
            remaining_timeout(30)

    def test_export_failure_does_not_change_business_result_or_leak_exception(self):
        class Unavailable(SpanExporter):
            def export(self, spans):
                return SpanExportResult.FAILURE
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(Unavailable()))
        with provider.get_tracer("test").start_as_current_span("request", record_exception=False):
            with operation("test.business"):
                result = 42
        self.assertEqual(result, 42)
        provider.shutdown()

    def test_stage_exception_text_is_not_recorded_as_span_event(self):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test")
        with patch("app.observability.trace.get_tracer", return_value=tracer):
            with self.assertRaises(ValueError), operation("stage.safe"):
                raise ValueError("private-text-sentinel")
        span = exporter.get_finished_spans()[0]
        self.assertEqual(span.status.status_code, StatusCode.ERROR)
        self.assertEqual(span.events, ())
        self.assertNotIn("private-text-sentinel", str(span.attributes))
        provider.shutdown()

    def test_logging_does_not_depend_on_valid_quota_configuration(self):
        record = logging.LogRecord("vietlaw", logging.ERROR, "", 0, "private-sentinel", (), None)
        with patch.dict(os.environ, {"CHAT_REQUESTS_PER_DAY": "invalid"}):
            value = JsonFormatter().format(record)
        self.assertNotIn("private-sentinel", value)


if __name__ == "__main__":
    unittest.main()
