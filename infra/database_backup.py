"""PostgreSQL custom-format backup/restore with credentials passed via environment."""
import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.engine import make_url


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["backup", "restore"])
    parser.add_argument("--file", type=Path, required=True)
    args = parser.parse_args()
    value = os.getenv("BACKUP_DATABASE_URL") or os.getenv("DATABASE_URL")
    if not value:
        parser.error("Set BACKUP_DATABASE_URL (or DATABASE_URL) in the process environment")
    url = make_url(value)
    if url.get_backend_name() not in {"postgresql", "postgres"}:
        parser.error("PostgreSQL URL required")
    environment = {**os.environ, "PGHOST": url.host or "127.0.0.1", "PGPORT": str(url.port or 5432),
        "PGUSER": url.username or "postgres", "PGPASSWORD": url.password or "", "PGDATABASE": url.database or "postgres",
        "PGSSLMODE": url.query.get("sslmode", "prefer"), "PGCONNECT_TIMEOUT": "5"}
    if args.command == "backup":
        if args.file.exists():
            parser.error("Backup destination already exists")
        args.file.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["pg_dump", "--format=custom", "--no-owner", "--no-acl", "--file", str(args.file)], env=environment, check=True)
        args.file.chmod(0o600)
        manifest = {"generated_at": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(args.file.read_bytes()).hexdigest(), "format": "postgresql-custom"}
        args.file.with_suffix(args.file.suffix+".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    else:
        manifest = json.loads(args.file.with_suffix(args.file.suffix+".manifest.json").read_text(encoding="utf-8"))
        if hashlib.sha256(args.file.read_bytes()).hexdigest() != manifest["sha256"]:
            parser.error("Backup integrity check failed")
        # No --clean: restore into an empty database, never silently destroy live tables.
        subprocess.run(["pg_restore", "--no-owner", "--no-acl", "--exit-on-error", "--dbname", url.database or "postgres", str(args.file)], env=environment, check=True)
    print(f"Database {args.command} completed.")


if __name__ == "__main__":
    main()
