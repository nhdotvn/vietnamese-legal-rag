"""One-shot migration/index bootstrap entrypoint for a release job."""
from pathlib import Path
import time
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.config import validate_settings
from app.database import engine
from app.observability import configure, flush
from app.vector_store import ensure_collection, get_qdrant_client


def main():
    configure()
    validate_settings()
    try:
        # API/worker pre-deploy commands can start together on Render.
        with engine.connect() as connection:
            expires = time.monotonic() + 180
            while True:
                locked = connection.execute(text("SELECT pg_try_advisory_lock(9348515)")).scalar()
                connection.commit()
                if locked:
                    break
                if time.monotonic() >= expires:
                    raise RuntimeError("migration_lock_timeout")
                time.sleep(1)
            try:
                command.upgrade(Config(str(Path(__file__).resolve().parents[1]/"alembic.ini")), "head")
                client = get_qdrant_client()
                try:
                    ensure_collection(client)
                finally:
                    client.close()
            finally:
                connection.execute(text("SELECT pg_advisory_unlock(9348515)"))
                connection.commit()
    finally:
        flush(1000)


if __name__ == "__main__":
    main()
