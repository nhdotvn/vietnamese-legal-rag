"""Identity ownership, request admission and durable ingestion metadata.

Legacy conversations remain ownerless until explicitly assigned by an operator.
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql as pg

revision = "d91e2a7b63c0"
down_revision = "c8fa28d6bd91"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("conversation_sessions", sa.Column("owner_id", pg.UUID(as_uuid=True), nullable=True))
    op.create_index("ix_conversation_sessions_owner_id", "conversation_sessions", ["owner_id"])
    for name, kind in (("source_object_key", sa.Text()), ("created_by", pg.UUID(as_uuid=True)), ("lease_token", pg.UUID(as_uuid=True))):
        op.add_column("ingestion_jobs", sa.Column(name, kind, nullable=True))
    op.create_table("user_profiles",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(320), nullable=False),
        sa.Column("role", sa.String(20), server_default="user", nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("role IN ('admin', 'user')", name="ck_user_profiles_role"),
    )
    op.create_table("audit_events",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("actor_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("action", sa.String(80), nullable=False),
        sa.Column("target_id", sa.String(100), nullable=False),
        sa.Column("details", pg.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_audit_events_created_at", "audit_events", ["created_at"])
    op.create_table("chat_turn_requests",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True),
        sa.Column("session_id", pg.UUID(as_uuid=True), sa.ForeignKey("conversation_sessions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("owner_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("client_request_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("payload_sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("http_status", sa.Integer(), nullable=True),
        sa.Column("response", pg.JSONB(), nullable=True),
        sa.Column("reserved_tokens", sa.Integer(), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("session_id", "client_request_id", name="uq_chat_turn_request"),
        sa.CheckConstraint("status IN ('running', 'completed', 'failed')", name="ck_chat_turn_requests_status"),
    )
    op.create_index("ix_chat_turn_owner_created", "chat_turn_requests", ["owner_id", "created_at"])
    op.create_index("ix_chat_turn_requests_created_at", "chat_turn_requests", ["created_at"])
    # Direct browser/Data API access must not bypass FastAPI ownership checks.
    for table in ("user_profiles", "audit_events", "chat_turn_requests", "conversation_sessions", "conversation_messages", "conversation_facts", "ingestion_jobs", "legal_documents", "legal_chunks"):
        op.execute(sa.text(f'ALTER TABLE "{table}" ENABLE ROW LEVEL SECURITY'))


def downgrade():
    op.drop_table("chat_turn_requests")
    op.drop_table("audit_events")
    op.drop_table("user_profiles")
    for name in ("source_object_key", "created_by", "lease_token"):
        op.drop_column("ingestion_jobs", name)
    op.drop_index("ix_conversation_sessions_owner_id", table_name="conversation_sessions")
    op.drop_column("conversation_sessions", "owner_id")
