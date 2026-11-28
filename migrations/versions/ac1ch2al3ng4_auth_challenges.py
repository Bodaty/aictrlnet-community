"""auth_challenges: MFA sign-in and enrollment state in the database, not Redis.

No tenant column and no row-level security: rows are found by the hash of an
unguessable token before any tenant is known, and name only the user.

Revision ID: ac1ch2al3ng4
Revises: rr1un2as3ow4
Create Date: 2026-11-28
"""
import sqlalchemy as sa
from alembic import op

revision = "ac1ch2al3ng4"
down_revision = "rr1un2as3ow4"
branch_labels = None
depends_on = None


def upgrade():
    if "auth_challenges" in sa.inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "auth_challenges",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("user_id", sa.String(36), nullable=False),
        sa.Column("payload", sa.Text(), nullable=True),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_auth_challenges_user_id", "auth_challenges", ["user_id"])
    op.create_index("ix_auth_challenges_expires_at", "auth_challenges", ["expires_at"])


def downgrade():
    op.drop_table("auth_challenges")
