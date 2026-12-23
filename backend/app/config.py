"""Runtime settings shared by HTTP, worker and operational commands."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def is_managed_runtime() -> bool:
    return bool(os.getenv("K_SERVICE") or os.getenv("CLOUD_RUN_JOB") or os.getenv("RENDER") == "true")


def runtime_version() -> str:
    return os.getenv("APP_VERSION") or os.getenv("RENDER_GIT_COMMIT", "local")


@dataclass(frozen=True)
class Settings:
    auth_mode: str
    supabase_url: str
    supabase_publishable_key: str
    storage_backend: str
    storage_bucket: str
    app_version: str
    rag_config_version: str
    requests_per_minute: int
    requests_per_day: int
    global_requests_per_day: int
    global_tokens_per_day: int
    token_reservation: int
    turn_timeout: int


def get_settings() -> Settings:
    return Settings(
        auth_mode=os.getenv("AUTH_MODE", "supabase"),
        supabase_url=os.getenv("SUPABASE_URL", "").rstrip("/"),
        supabase_publishable_key=os.getenv("SUPABASE_PUBLISHABLE_KEY", ""),
        storage_backend=os.getenv("STORAGE_BACKEND", "local"),
        storage_bucket=os.getenv("SUPABASE_STORAGE_BUCKET", "legal-sources"),
        app_version=runtime_version(),
        rag_config_version=os.getenv("RAG_CONFIG_VERSION", "v1"),
        requests_per_minute=int(os.getenv("CHAT_REQUESTS_PER_MINUTE", "5")),
        requests_per_day=int(os.getenv("CHAT_REQUESTS_PER_DAY", "20")),
        global_requests_per_day=int(os.getenv("GLOBAL_CHAT_REQUESTS_PER_DAY", "100")),
        global_tokens_per_day=int(os.getenv("GLOBAL_LLM_TOKENS_PER_DAY", "1000000")),
        token_reservation=int(os.getenv("LLM_TOKENS_RESERVED_PER_TURN", "100000")),
        turn_timeout=int(os.getenv("CHAT_TURN_TIMEOUT_SECONDS", "180")),
    )


def validate_settings() -> None:
    settings = get_settings()
    if settings.auth_mode not in {"supabase", "disabled"}:
        raise RuntimeError("Unsupported AUTH_MODE")
    if settings.storage_backend not in {"local", "supabase"}:
        raise RuntimeError("Unsupported STORAGE_BACKEND")
    if is_managed_runtime():
        if settings.auth_mode != "supabase" or settings.storage_backend != "supabase":
            raise RuntimeError("Managed deployment requires Supabase authentication and durable storage")
        if not settings.supabase_url.startswith("https://") or not os.getenv("QDRANT_URL", "").startswith("https://"):
            raise RuntimeError("Managed deployment requires HTTPS for Supabase and Qdrant")
    if settings.auth_mode == "supabase" and not settings.supabase_url:
        raise RuntimeError("SUPABASE_URL is required")
    if any(value <= 0 for value in (
        settings.requests_per_minute, settings.requests_per_day,
        settings.global_requests_per_day, settings.global_tokens_per_day,
        settings.token_reservation, settings.turn_timeout,
    )):
        raise RuntimeError("Quota and timeout settings must be positive")
