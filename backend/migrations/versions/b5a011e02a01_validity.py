"""Persist validity metadata through asynchronous PDF ingestion."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "b5a011e02a01"
down_revision = "e04a8c12d570"
branch_labels = None
depends_on = None


def upgrade():
    for table in ("legal_documents", "ingestion_jobs"):
        if table == "ingestion_jobs":
            for key in ("effective_from", "effective_to"):
                op.add_column(table, sa.Column(key, sa.Date()))
        op.add_column(table, sa.Column("document_type", sa.String(100)))
        for key in ("amends", "replaces"):
            op.add_column(table, sa.Column(key, JSONB(), nullable=False, server_default="[]"))


def downgrade():
    for table in ("legal_documents", "ingestion_jobs"):
        for key in ("amends", "replaces", "document_type"):
            op.drop_column(table, key)
        if table == "ingestion_jobs":
            for key in ("effective_from", "effective_to"):
                op.drop_column(table, key)
