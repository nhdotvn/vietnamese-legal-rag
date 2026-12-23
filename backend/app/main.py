from contextlib import ExitStack, asynccontextmanager
import logging
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.bm25 import vietnamese_terms
from app.chat_api import router as chat_router
from app.database import engine
from app.ingestion.api import router as ingestion_router
from app.admin_api import router as admin_router
from app.config import validate_settings
from app.observability import RequestTelemetryMiddleware, configure, deadline, event, flush
from app.openrouter import close_openrouter, warm_openrouter
from app.vector_store import QDRANT_COLLECTION, close_search_client, get_qdrant_client, search_client

configure()


def _warm_database():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def _warm_qdrant():
    with deadline(2):
        search_client(sparse=True)


@asynccontextmanager
async def lifespan(app):
    validate_settings()
    with ExitStack() as cleanup:
        cleanup.callback(engine.dispose)
        cleanup.callback(close_search_client)
        cleanup.callback(close_openrouter)
        cleanup.callback(flush, 1000)
        for component, warm in (
            ("underthesea", lambda: vietnamese_terms("quyền sử dụng đất")),
            ("postgres", _warm_database),
            ("qdrant", _warm_qdrant),
            ("openrouter", warm_openrouter),
        ):
            try:
                warm()
            except Exception as exc:
                event("startup.warmup_failed", level=logging.WARNING,
                      stage=component, exception_type=type(exc).__name__)
        yield


# app.observability owns content-free spans; the built-in ones add URLs, client data and quota.
app = FastAPI(title="VietLaw API", version="0.2.0", lifespan=lifespan, telemetry={"tracing": False})
app.add_middleware(RequestTelemetryMiddleware)
# Static hosting calls the public API directly. Only explicit frontend origins
# are allowed; JWTs travel in Authorization headers, not cross-site cookies.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip().rstrip("/") for origin in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",") if origin.strip()],
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
    expose_headers=["X-Request-ID"],
)
app.include_router(chat_router)
app.include_router(ingestion_router)
app.include_router(admin_router)


@app.exception_handler(SQLAlchemyError)
async def storage_exception(request: Request, exc: SQLAlchemyError):
    event("storage.failed", exception_type=type(exc).__name__, error_code="storage_unavailable")
    return JSONResponse(status_code=503, content={"detail": {"code": "storage_unavailable"}})


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": {
        "code": "invalid_request", "fields": [list(error["loc"]) for error in exc.errors()],
    }})


@app.exception_handler(Exception)
async def unexpected_failure(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    event("http.failed", request_id=request_id, exception_type=type(exc).__name__, error_code="internal_error")
    return JSONResponse(status_code=500, content={"detail": {"code": "internal_error"}},
                        headers={"X-Request-ID": request_id})


@app.get("/health/live")
def live():
    return {"status": "alive"}


@app.get("/health")
@app.get("/health/ready")
def health() -> dict[str, str]:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:
        event("health.not_ready", error_code="postgres_unavailable", exception_type=type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail={"code": "postgres_unavailable"},
        ) from exc

    try:
        client = get_qdrant_client(timeout=2)
        try:
            if not client.collection_exists(QDRANT_COLLECTION):
                event("health.not_ready", error_code="index_not_initialized")
                raise HTTPException(503, detail={"code": "index_not_initialized"})
        finally:
            client.close()
    except HTTPException:
        raise
    except Exception as exc:
        event("health.not_ready", error_code="qdrant_unavailable", exception_type=type(exc).__name__)
        raise HTTPException(503, detail={"code": "qdrant_unavailable"}) from exc
    return {"status": "alive", "postgres": "connected", "qdrant": "connected"}
