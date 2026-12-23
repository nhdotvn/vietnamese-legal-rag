"""Best-effort wake-up; the durable ledger and scheduled watchdog recover misses."""

import logging
import os

from app.observability import event


def dispatch_worker() -> bool:
    # Render runs a dedicated process that polls the durable PostgreSQL ledger.
    if os.getenv("RENDER") == "true":
        return False
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    region = os.getenv("CLOUD_RUN_REGION")
    job = os.getenv("INGESTION_CLOUD_RUN_JOB")
    if not all((project, region, job)):
        return False
    try:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession
        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        with AuthorizedSession(credentials) as session:
            response = session.post(
                f"https://run.googleapis.com/v2/projects/{project}/locations/{region}/jobs/{job}:run",
                json={}, timeout=10,
            )
            if not response.ok:
                event("worker.dispatch_failed", level=logging.WARNING, status_code=response.status_code)
                return False
        event("worker.dispatched")
        return True
    except Exception as exc:
        event("worker.dispatch_failed", level=logging.WARNING, exception_type=type(exc).__name__)
        return False
