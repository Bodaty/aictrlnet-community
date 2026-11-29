"""daily_counters: per-tenant daily counters in the database, not Redis (G96).

A tenant's daily AI spend and other per-day limits count here, so they hold on
every instance and on hosted, which runs no Redis. Row-level security comes in
dc2rl3ct4rs5.

Revision ID: dc1ou2nt3rs4
Revises: hb1ow2nr3ev4
Create Date: 2026-11-28
"""
import sqlalchemy as sa
from alembic import op

revision = "dc1ou2nt3rs4"
down_revision = "hb1ow2nr3ev4"
branch_labels = None
depends_on = None


def upgrade():
    if "daily_counters" in sa.inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "daily_counters",
        sa.Column("tenant_id", sa.String(36), nullable=False, server_default=sa.text("'default-tenant'")),
        sa.Column("counter_key", sa.String(200), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("value", sa.Numeric(18, 6), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("tenant_id", "counter_key", "day", name="pk_daily_counters"),
    )
    op.create_index("ix_daily_counters_tenant_id", "daily_counters", ["tenant_id"])


def downgrade():
    op.drop_table("daily_counters")
