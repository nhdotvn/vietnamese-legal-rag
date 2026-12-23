"""Explicit operator actions, never inferred from signup metadata."""
import argparse
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.database import engine
from app.models import AuditEvent, ConversationSession, UserProfile
from app.observability import configure, event, flush


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    admin = sub.add_parser("bootstrap-admin")
    admin.add_argument("--user-id", type=UUID, required=True)
    admin.add_argument("--email", required=True)
    assign = sub.add_parser("assign-legacy-sessions")
    assign.add_argument("--owner-id", type=UUID, required=True)
    sub.add_parser("init-index")
    args = parser.parse_args()
    configure()
    try:
        if args.command == "init-index":
            from app.vector_store import ensure_collection, get_qdrant_client
            client = get_qdrant_client()
            try:
                ensure_collection(client)
            finally:
                client.close()
            return
        with Session(engine) as db, db.begin():
            db.execute(text("SELECT pg_advisory_xact_lock(9348512)"))
            if args.command == "bootstrap-admin":
                db.execute(insert(UserProfile).values(id=args.user_id, email=args.email, role="admin", is_active=True)
                           .on_conflict_do_update(index_elements=[UserProfile.id], set_={"role": "admin", "is_active": True}))
                db.add(AuditEvent(actor_id=args.user_id, action="operator.bootstrap_admin", target_id=str(args.user_id), details={}))
            elif args.command == "assign-legacy-sessions":
                profile = db.scalar(select(UserProfile).where(UserProfile.id == args.owner_id))
                if profile is None:
                    raise ValueError("owner_profile_not_found")
                result = db.execute(update(ConversationSession).where(ConversationSession.owner_id.is_(None)).values(owner_id=args.owner_id, updated_at=datetime.now(timezone.utc)))
                db.add(AuditEvent(actor_id=args.owner_id, action="operator.assign_legacy_sessions", target_id=str(args.owner_id), details={"count": result.rowcount}))
        event("operator.completed")
    finally:
        flush(1000)


if __name__ == "__main__":
    main()
