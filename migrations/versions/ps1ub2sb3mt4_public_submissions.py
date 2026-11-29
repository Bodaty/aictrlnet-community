"""public_submissions: submissions to a workflow's public entry point (G105).

One row per web or email submission: salted sender hash, hash of the result
token, status and the kept verdict. No content. Row-level security comes in
ps2rl3sp4ub5.

Revision ID: ps1ub2sb3mt4
Revises: dc2rl3ct4rs5
Create Date: 2026-11-28
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "ps1ub2sb3mt4"
down_revision = "dc2rl3ct4rs5"
branch_labels = None
depends_on = None


def upgrade():
    if "public_submissions" in sa.inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "public_submissions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", sa.String(36), nullable=False, server_default=sa.text("'default-tenant'")),
        sa.Column("entry_slug", sa.String(50), nullable=False),
        sa.Column("workflow_id", sa.String(36), nullable=False),
        sa.Column(
            "execution_id", postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workflow_executions.id", ondelete="SET NULL"), nullable=True,
        ),
        sa.Column("channel", sa.String(10), nullable=False),
        sa.Column("sender_hash", sa.String(64), nullable=False),
        sa.Column("result_token_hash", sa.String(64), nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("share_opt_in", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("feedback", sa.JSON(), nullable=True),
        sa.Column("staged_file_id", sa.String(36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("content_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_message_hash", sa.String(64), nullable=True),
        sa.UniqueConstraint("result_token_hash", name="uq_public_submissions_result_token_hash"),
        sa.UniqueConstraint("tenant_id", "source_message_hash", name="uq_public_submissions_tenant_source_message"),
    )
    op.create_index("ix_public_submissions_tenant_id", "public_submissions", ["tenant_id"])
    op.create_index("ix_public_submissions_workflow_id", "public_submissions", ["workflow_id"])
    op.create_index("ix_public_submissions_sender_hash", "public_submissions", ["sender_hash"])
    op.create_index("ix_public_submissions_content_expires_at", "public_submissions", ["content_expires_at"])


def downgrade():
    op.drop_table("public_submissions")
