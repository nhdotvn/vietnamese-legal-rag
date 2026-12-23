"""Preserve quotas after session deletion; replay content is scrubbed by the store."""
from alembic import op
import sqlalchemy as sa

revision = "e04a8c12d570"
down_revision = "d91e2a7b63c0"
branch_labels = None
depends_on = None


def upgrade():
    op.drop_constraint("chat_turn_requests_session_id_fkey", "chat_turn_requests", type_="foreignkey")
    op.alter_column("chat_turn_requests", "session_id", nullable=True)
    op.create_foreign_key("fk_chat_turn_requests_session", "chat_turn_requests", "conversation_sessions", ["session_id"], ["id"], ondelete="SET NULL")


def downgrade():
    # Deleted conversations cannot be reconstructed. Keep the additive schema on rollback.
    raise RuntimeError("Restore a backup to revert the admission retention migration")
