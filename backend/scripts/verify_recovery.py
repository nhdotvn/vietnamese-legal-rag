"""Exercise pg_dump/pg_restore in the explicitly disposable integration project."""
import os
import subprocess
from pathlib import Path
from uuid import uuid4

from app.conversation_store import ConversationStore
from app.database import engine


def main():
    if not os.getenv("TEST_DATABASE_URL") or engine.url.database != "vietlaw_test":
        raise RuntimeError("Disposable TEST_DATABASE_URL with database vietlaw_test is required")
    from sqlalchemy.engine import make_url
    if engine.url != make_url(os.environ["TEST_DATABASE_URL"]):
        raise RuntimeError("DATABASE_URL and TEST_DATABASE_URL must match")
    root = Path(__file__).resolve().parents[2]
    prefix = ["docker", "compose", "-f", str(root/"docker-compose.test.yml"), "-p", "vietlaw-check", "exec", "-T", "postgres"]
    suffix = uuid4().hex[:12]
    database, dump = f"vietlaw_restore_{suffix}", f"/tmp/vietlaw_restore_{suffix}.dump"
    store = ConversationStore(owner_id=uuid4())
    session = store.create_session("synthetic-restore-canary")
    def run(*args, capture=False):
        return subprocess.run([*prefix, *args], check=True, text=True, capture_output=capture)
    created = False
    try:
        run("pg_dump", "-U", "vietlaw_test", "-d", "vietlaw_test", "-Fc", "--no-owner", "--no-acl", "-f", dump)
        run("createdb", "-U", "vietlaw_test", database)
        created = True
        run("pg_restore", "-U", "vietlaw_test", "-d", database, "--no-owner", "--no-acl", "--exit-on-error", dump)
        result = run("psql", "-U", "vietlaw_test", "-d", database, "-tAc",
            f"SELECT count(*) FROM conversation_sessions WHERE id='{session.id}' AND owner_id='{store.owner_id}'", capture=True)
        if result.stdout.strip() != "1":
            raise RuntimeError("restored_canary_missing")
        print("Recovery verified: custom-format dump restored ownership and canary into an isolated database.")
    finally:
        store.delete_session(session.id)
        if created:
            run("dropdb", "-U", "vietlaw_test", database)
        run("rm", "-f", dump)


if __name__ == "__main__":
    main()
