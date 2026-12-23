"""Behaviour that only the managed free tiers exercise."""
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from qdrant_client import QdrantClient, models

from app import observability, vector_store
from app.main import app


@unittest.skipUnless(os.getenv("TEST_QDRANT_URL"), "requires disposable Qdrant")
class StrictModeTest(unittest.TestCase):
    def test_application_filters_work_under_qdrant_cloud_strict_mode(self):
        name = "deployment_strict_" + uuid4().hex
        client = QdrantClient(url=os.environ["TEST_QDRANT_URL"])
        self.addCleanup(client.close)
        self.addCleanup(client.delete_collection, name)
        with patch.object(vector_store, "QDRANT_COLLECTION", name):
            vector_store.ensure_collection(client)
            vector_store.ensure_collection(client)  # A second bootstrap must be harmless.
        client.update_collection(name, strict_mode_config=models.StrictModeConfig(
            enabled=True, unindexed_filtering_retrieve=False, unindexed_filtering_update=False))
        for key, value in (("document_id", str(uuid4())), ("embedding_model", "m"),
                           ("embedding_dimensions", 1536), ("bm25_schema", "s")):
            with self.subTest(key=key):
                client.query_points(name, query=[1.0] + [0.0] * (vector_store.EMBEDDING_DIMENSIONS - 1),
                                    query_filter=models.Filter(must=[models.FieldCondition(
                                        key=key, match=models.MatchValue(value=value))]))


class HealthTraceTest(unittest.TestCase):
    def test_health_polling_is_not_exported_but_requests_are(self):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.addCleanup(provider.shutdown)
        with patch.object(observability.trace, "get_tracer", return_value=provider.get_tracer("vietlaw")):
            health = TestClient(app).get("/health/live")
            self.assertIn("x-request-id", health.headers)
            self.assertEqual(exporter.get_finished_spans(), ())
            TestClient(app).get("/auth/config")
        self.assertEqual([span.attributes["http.route"] for span in exporter.get_finished_spans()], ["/auth/config"])

    def test_only_application_spans_are_exported(self):
        """FastAPI's own spans carry URLs and client data, and double the trace volume."""
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.addCleanup(provider.shutdown)
        with patch.object(observability.trace, "get_tracer_provider", return_value=provider):
            client = TestClient(app)
            client.get("/health/live")
            self.assertEqual(exporter.get_finished_spans(), ())
            client.get("/auth/config?probe=private")
        spans = exporter.get_finished_spans()
        self.assertEqual([span.name for span in spans], ["http.request"])
        self.assertNotIn("private", str(dict(spans[0].attributes)))


if __name__ == "__main__":
    unittest.main()
