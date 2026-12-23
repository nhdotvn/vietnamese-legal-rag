import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from app import observability as obs


class TelemetryTest(unittest.TestCase):
    def test_wire_payload(self):
        requests = []

        class Receiver(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, self.headers.get("Authorization"), self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.end_headers()

        server = HTTPServer(("127.0.0.1", 0), Receiver)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with patch.dict(os.environ, LANGFUSE_BASE_URL=f"http://127.0.0.1:{server.server_port}",
                        LANGFUSE_PUBLIC_KEY="public", LANGFUSE_SECRET_KEY="private-key"):
            exporter = obs.langfuse_exporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.addCleanup(provider.shutdown)

        @obs.traced("provider.generate")
        def generate(question, **kwargs):
            return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4))

        with patch.object(obs.trace, "get_tracer", return_value=provider.get_tracer("vietlaw")):
            with obs.operation("chat.turn", turn_id="test", email="private-email") as turn:
                generate("private-question", model="test-model", api_key="private-key")
                obs.record_usage("test-model", 12, 4, span=turn)
                with self.assertRaises(ValueError), obs.operation("retrieval.hybrid"):
                    raise ValueError("private-error")
        self.assertEqual(len(requests), 3)
        spans = {}
        for path, auth, data in requests:
            self.assertEqual(path, "/api/public/otel/v1/traces")
            self.assertTrue(auth.startswith("Basic "))
            self.assertNotIn(b"private-", data)
            span = ExportTraceServiceRequest.FromString(data).resource_spans[0].scope_spans[0].spans[0]
            spans[span.name] = span
            attrs = {a.key: a.value for a in span.attributes}
            self.assertGreaterEqual(attrs["duration_ms"].double_value, 0)
            if span.name != "retrieval.hybrid":
                self.assertEqual(attrs["gen_ai.request.model"].string_value, "test-model")
                self.assertEqual(attrs["gen_ai.usage.input_tokens"].int_value, 12)
                self.assertEqual(attrs["gen_ai.usage.output_tokens"].int_value, 4)
        self.assertEqual(spans["provider.generate"].parent_span_id, spans["chat.turn"].span_id)
        self.assertEqual(spans["retrieval.hybrid"].status.code, 2)
