import os
from functools import wraps
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import DeclarativeBase

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = make_url(os.environ["DATABASE_URL"].replace("postgres://", "postgresql+psycopg://", 1).replace("postgresql://", "postgresql+psycopg://", 1)) if os.getenv("DATABASE_URL") else URL.create(
    drivername="postgresql+psycopg",
    username=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
    host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
    port=int(os.getenv("POSTGRES_PORT", "5432")),
    database=os.environ["POSTGRES_DB"],
)

engine = create_engine(
    DATABASE_URL,
    pool_size=int(os.getenv("DB_POOL_SIZE", "3")),
    max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "0")),
    pool_timeout=5, pool_recycle=300,
    connect_args={"connect_timeout": 5},
    hide_parameters=True,
)


@event.listens_for(engine, "connect")
def set_statement_timeout(connection, record):
    # Session poolers may reject the PostgreSQL `options` startup parameter.
    previous = connection.autocommit
    connection.autocommit = True
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT set_config('statement_timeout', %s, false)",
                           (os.getenv("DB_STATEMENT_TIMEOUT_MS", "10000"),))
    finally:
        connection.autocommit = previous


class Base(DeclarativeBase):
    pass


def retry_disconnect(operation):
    """Retry only an idempotent operation, with a fresh session after disconnect."""
    @wraps(operation)
    def run(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except DBAPIError as exc:
            if not exc.connection_invalidated:
                raise
        return operation(*args, **kwargs)
    return run
