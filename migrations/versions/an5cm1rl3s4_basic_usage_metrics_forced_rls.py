"""Community basic_usage_metrics: forced row-level security (RLS sweep 6, tranche 5).

basic_usage_metrics carried a tenant_id and no row-level security (NO_FORCED_RLS). It gets the usual
policies (the tenant's own rows, or an admin session) with FORCE, because hosted connects as the
table's owner. Its readers run on the request's bound session; the platform usage limiter, which read
and created a row keyed by the user id, now uses the session's tenant.

Revision ID: an5cm1rl3s4
Revises: mt3cm1rl3s4
"""

import sqlalchemy as sa
from alembic import op

revision = "an5cm1rl3s4"
down_revision = "mt3cm1rl3s4"
branch_labels = None
depends_on = None

TABLES = ["basic_usage_metrics"]


def upgrade():
    existing = set(sa.inspect(op.get_bind()).get_table_names())
    for table in TABLES:
        if table not in existing:
            continue
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
        op.execute(f"""
            CREATE POLICY tenant_isolation_{table} ON {table}
            FOR ALL
            USING (tenant_id::text = current_setting('app.current_tenant_id', true))
            WITH CHECK (tenant_id::text = current_setting('app.current_tenant_id', true))
        """)
        op.execute(f"DROP POLICY IF EXISTS admin_bypass_{table} ON {table}")
        op.execute(f"""
            CREATE POLICY admin_bypass_{table} ON {table}
            FOR ALL
            USING (coalesce(nullif(current_setting('app.is_admin', true), ''), 'false')::boolean)
        """)



def downgrade():
    existing = set(sa.inspect(op.get_bind()).get_table_names())
    for table in TABLES:
        if table not in existing:
            continue
        op.execute(f"DROP POLICY IF EXISTS admin_bypass_{table} ON {table}")
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
