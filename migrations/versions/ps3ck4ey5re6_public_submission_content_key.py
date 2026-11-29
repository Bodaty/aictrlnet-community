"""public_submissions: content_key and verdict_reused, for reusing a recent verdict.

content_key is a salted hash of a normalized message plus its link evidence, set
while the submission is pending and erased with the content by the purge.
verdict_reused marks a result copied from an earlier check. Row-level security
(ps2rl3sp4ub5) already covers the table.

Revision ID: ps3ck4ey5re6
Revises: ps2rl3sp4ub5
Create Date: 2026-11-28
"""
import sqlalchemy as sa
from alembic import op

revision = "ps3ck4ey5re6"
down_revision = "ps2rl3sp4ub5"
branch_labels = None
depends_on = None

INDEX = "ix_public_submissions_tenant_content_key"


def upgrade():
    inspector = sa.inspect(op.get_bind())
    columns = {c["name"] for c in inspector.get_columns("public_submissions")}
    if "content_key" not in columns:
        op.add_column("public_submissions", sa.Column("content_key", sa.String(64), nullable=True))
    if "verdict_reused" not in columns:
        op.add_column("public_submissions", sa.Column(
            "verdict_reused", sa.Boolean(), nullable=False, server_default=sa.text("false")))
    if INDEX not in {i["name"] for i in inspector.get_indexes("public_submissions")}:
        op.create_index(INDEX, "public_submissions", ["tenant_id", "content_key"])


def downgrade():
    inspector = sa.inspect(op.get_bind())
    if INDEX in {i["name"] for i in inspector.get_indexes("public_submissions")}:
        op.drop_index(INDEX, table_name="public_submissions")
    columns = {c["name"] for c in inspector.get_columns("public_submissions")}
    for name in ("verdict_reused", "content_key"):
        if name in columns:
            op.drop_column("public_submissions", name)
