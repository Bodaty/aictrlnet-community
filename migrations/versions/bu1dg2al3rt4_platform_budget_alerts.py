"""Budget alerts on external automation-platform spend are stored per tenant.

They lived only in Redis (the hosted service runs none), the write always failed while the API
answered "saved", and the budget status never read one. platform_budget_alerts holds one active
alert per user, stamped with the user's tenant, under forced row-level security from creation:
the same tenant_isolation_ and admin_bypass_ policies as every tenant table (ct2rl3sc4ty5).

Revision ID: bu1dg2al3rt4
Revises: cl1rl2fo3rc4
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "bu1dg2al3rt4"
down_revision = "cl1rl2fo3rc4"
branch_labels = None
depends_on = None

TABLE = "platform_budget_alerts"


def upgrade():
    op.create_table(
        TABLE,
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_id", sa.String(36), nullable=False),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("monthly_limit", sa.Numeric(12, 2), nullable=False),
        sa.Column("daily_limit", sa.Numeric(12, 2), nullable=True),
        sa.Column("alert_thresholds", sa.JSON(), nullable=False, server_default=sa.text("'[0.5, 0.8, 0.95]'")),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("monthly_limit > 0", name="ck_platform_budget_alerts_monthly_positive"),
        sa.CheckConstraint("daily_limit IS NULL OR daily_limit > 0", name="ck_platform_budget_alerts_daily_positive"),
    )
    op.create_index("uq_platform_budget_alerts_active_user", TABLE, ["tenant_id", "user_id"], unique=True,
                    postgresql_where=sa.text("is_active"))

    op.execute(f"ALTER TABLE {TABLE} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {TABLE} FORCE ROW LEVEL SECURITY")
    op.execute(f"""
        CREATE POLICY tenant_isolation_{TABLE} ON {TABLE}
        FOR ALL
        USING (tenant_id::text = current_setting('app.current_tenant_id', true))
        WITH CHECK (tenant_id::text = current_setting('app.current_tenant_id', true))
    """)
    op.execute(f"""
        CREATE POLICY admin_bypass_{TABLE} ON {TABLE}
        FOR ALL
        USING (coalesce(nullif(current_setting('app.is_admin', true), ''), 'false')::boolean)
    """)


def downgrade():
    op.drop_table(TABLE)
