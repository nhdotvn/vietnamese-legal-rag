"""Content-free structured events and bounded OpenTelemetry instrumentation."""

import asyncio
import functools
import json
import logging
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from uuid import uuid4

from opentelemetry import propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace import Status, StatusCode

from app.config import runtime_version

_context: ContextVar[dict] = ContextVar("observability_context", default={})
_deadline: ContextVar[float | None] = ContextVar("turn_deadline", default=None)
_provider: TracerProvider | None = None
_SAFE_NAME = re.compile(r"^[a-zA-Z0-9_.:-]{1,120}$")
_FIELDS = frozenset({
    "request_id", "turn_id", "job_id", "stage", "duration_ms", "outcome",
    "error_code", "exception_type", "model", "provider", "prompt_tokens",
    "completion_tokens", "attempt", "queue_wait_ms", "status_code", "method",
    "route", "queued_count", "expired_count", "oldest_queued_seconds",
    "retry_count", "failed_count", "processed_count", "evidence_count",
    "citation_count", "issue_count", "progress_current", "progress_total",
    "client_disconnected", "document_id", "exporter", "index_version", "upload_id",
    "evidence_status", "candidate_count", "omitted_evidence_count",
    "context_bytes", "context_limit_bytes", "candidate_bytes", "issue_index",
})


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Library messages/exception strings can contain prompts, URLs or secrets.
        name = getattr(record, "event", "library_event")
        if not isinstance(name, str) or not _SAFE_NAME.fullmatch(name):
            name = "application_event"
        value = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": record.levelname, "event": name, "message": name,
            "service": os.getenv("OTEL_SERVICE_NAME", "vietlaw-api"),
            "app_version": runtime_version(),
            "rag_config_version": os.getenv("RAG_CONFIG_VERSION", "v1"),
        }
        fields = {**_context.get(), **getattr(record, "fields", {})}
        value.update({key: val[:240] if isinstance(val, str) else val
                      for key, val in fields.items() if key in _FIELDS and isinstance(val, (str, int, float, bool))})
        if record.exc_info and record.exc_info[0]:
            value["exception_type"] = record.exc_info[0].__name__
        span = trace.get_current_span().get_span_context()
        if span.is_valid:
            value.update(trace_id=f"{span.trace_id:032x}", span_id=f"{span.span_id:016x}")
            project = os.getenv("GOOGLE_CLOUD_PROJECT")
            if project:
                value["logging.googleapis.com/trace"] = f"projects/{project}/traces/{span.trace_id:032x}"
                value["logging.googleapis.com/spanId"] = f"{span.span_id:016x}"
        return json.dumps(value, ensure_ascii=False, default=str)


def event(name: str, *, level: int = logging.INFO, **fields) -> None:
    logging.getLogger("vietlaw").log(level, name, extra={"event": name, "fields": fields})


def langfuse_exporter():
    from base64 import b64encode
    from urllib.parse import urlsplit
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    base = os.environ["LANGFUSE_BASE_URL"].rstrip("/")
    url = urlsplit(base)
    if not url.hostname or url.username or url.query or url.fragment or not (
        url.scheme == "https" or (url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"})
    ):
        raise ValueError("Invalid Langfuse endpoint")
    public, secret = os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"]
    if not public or not secret:
        raise ValueError("Langfuse credentials missing")
    auth = b64encode(f"{public}:{secret}".encode()).decode()
    return OTLPSpanExporter(endpoint=base + "/api/public/otel/v1/traces",
                            headers={"Authorization": "Basic " + auth}, timeout=2)


def record_usage(model, prompt_tokens=None, completion_tokens=None, *, generation=False, span=None):
    span = span or trace.get_current_span()
    if model:
        span.set_attribute("gen_ai.request.model", model)
    if generation:
        span.set_attribute("langfuse.observation.type", "generation")
    for key, value in (("input", prompt_tokens), ("output", completion_tokens)):
        if isinstance(value, int) and value >= 0:
            span.set_attribute(f"gen_ai.usage.{key}_tokens", value)


def configure() -> None:
    global _provider
    if _provider is not None:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.getLogger().handlers = [handler]
    logging.getLogger().setLevel(os.getenv("LOG_LEVEL", "INFO"))
    for name in ("httpx", "httpcore", "uvicorn.access", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    _provider = TracerProvider(resource=Resource.create({
        "service.name": os.getenv("OTEL_SERVICE_NAME", "vietlaw-api"),
        "service.version": runtime_version(),
    }))
    exporter_name = os.getenv("OTEL_TRACES_EXPORTER", "none")
    exporter = None
    try:
        if exporter_name == "console":
            exporter = ConsoleSpanExporter()
        elif exporter_name == "otlp":
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            exporter = OTLPSpanExporter(timeout=2)
        elif exporter_name == "cloud_trace":
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
            from google.cloud.trace_v2 import TraceServiceClient
            class BoundedTraceClient:
                def __init__(self):
                    self.client = TraceServiceClient()

                def batch_write_spans(self, request):
                    return self.client.batch_write_spans(request=request, timeout=2, retry=None)
            exporter = CloudTraceSpanExporter(project_id=os.getenv("GOOGLE_CLOUD_PROJECT"), client=BoundedTraceClient())
        elif exporter_name != "none":
            raise RuntimeError("Unsupported OTEL_TRACES_EXPORTER")
    except Exception as exc:
        event("telemetry.exporter_disabled", level=logging.WARNING, exporter=exporter_name,
              exception_type=type(exc).__name__)
    if exporter is not None:
        _provider.add_span_processor(BatchSpanProcessor(
            exporter, max_queue_size=256, max_export_batch_size=64,
            schedule_delay_millis=200, export_timeout_millis=2000,
        ))
    if os.getenv("LANGFUSE_BASE_URL"):
        try:
            _provider.add_span_processor(BatchSpanProcessor(
                langfuse_exporter(), max_queue_size=256, max_export_batch_size=64, schedule_delay_millis=200,
            ))
        except Exception as exc:
            event("telemetry.exporter_disabled", level=logging.WARNING, exporter="langfuse",
                  exception_type=type(exc).__name__)
    trace.set_tracer_provider(_provider)


def flush(timeout_ms: int = 500) -> None:
    if _provider is not None:
        try:
            _provider.force_flush(timeout_millis=timeout_ms)
        except Exception as exc:
            event("telemetry.flush_failed", level=logging.WARNING, exception_type=type(exc).__name__)


@contextmanager
def bind_context(**fields):
    token = _context.set({**_context.get(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


@contextmanager
def deadline(seconds: float):
    outer = _deadline.get()
    end = time.monotonic() + seconds
    token = _deadline.set(min(end, outer) if outer is not None else end)
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining_timeout(default: float) -> float:
    end = _deadline.get()
    if end is None:
        return default
    remaining = end - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("turn_deadline_exceeded")
    return min(default, remaining)


@contextmanager
def operation(name: str, **fields):
    attrs = {key: val for key, val in {**_context.get(), **fields}.items() if key in _FIELDS and val is not None}
    started = time.perf_counter()
    with trace.get_tracer("vietlaw").start_as_current_span(
        name, attributes=attrs, record_exception=False, set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as exc:
            span.set_status(Status(StatusCode.ERROR))
            event("stage.failed", level=logging.ERROR, stage=name,
                  exception_type=type(exc).__name__, duration_ms=round((time.perf_counter()-started)*1000, 2))
            raise
        else:
            event("stage.completed", stage=name, duration_ms=round((time.perf_counter()-started)*1000, 2))
        finally:
            span.set_attribute("duration_ms", (time.perf_counter() - started) * 1000)


def traced(name: str):
    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            remaining_timeout(1)
            with operation(name, **{key: value for key, value in kwargs.items() if key in {"model", "provider"}}) as span:
                result = function(*args, **kwargs)
                usage = getattr(result, "usage", None)
                if usage is not None:
                    fields = {key: value for key in ("prompt_tokens", "completion_tokens")
                              if isinstance(value := getattr(usage, key, None), int)}
                    for key, value in fields.items():
                        if isinstance(value, int):
                            span.set_attribute(key, value)
                    record_usage(kwargs.get("model"), generation=True, span=span, **fields)
                    event("provider.completed", stage=name, model=kwargs.get("model"), **fields)
                return result
        return wrapped
    return decorate


class RequestTelemetryMiddleware:
    """Pure ASGI middleware: span covers the entire streamed response."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope.get("headers", [])}
        started = time.perf_counter()
        status_code = 500
        disconnected = False

        async def observed_receive():
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
            return message

        async def observed_send(message):
            nonlocal status_code, disconnected
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message["headers"] = [*message.get("headers", []), (b"x-request-id", request_id.encode())]
            try:
                await send(message)
            except OSError:
                disconnected = True
                raise

        # Host health polling would exhaust the free trace quota; it stays in the logs.
        polling = scope["path"] == "/health" or scope["path"].startswith("/health/")
        request_span = trace.use_span(trace.INVALID_SPAN) if polling else trace.get_tracer(
            "vietlaw").start_as_current_span(
                "http.request", context=propagate.extract(headers),
                record_exception=False, set_status_on_exception=False)
        with bind_context(request_id=request_id):
            with request_span as span:
                try:
                    await self.app(scope, observed_receive, observed_send)
                except BaseException:
                    span.set_status(Status(StatusCode.ERROR))
                    raise
                finally:
                    route = getattr(scope.get("route"), "path", "unmatched")
                    span.set_attribute("http.route", route)
                    span.set_attribute("http.response.status_code", status_code)
                    if status_code >= 500:
                        span.set_status(Status(StatusCode.ERROR))
                    event("http.completed", route=route, method=scope["method"],
                          status_code=status_code, client_disconnected=disconnected,
                          duration_ms=round((time.perf_counter()-started)*1000, 2))
            if os.getenv("OTEL_FLUSH_ON_RESPONSE", "false").lower() == "true":
                try:
                    await asyncio.wait_for(asyncio.to_thread(flush), timeout=0.6)
                except TimeoutError:
                    pass
