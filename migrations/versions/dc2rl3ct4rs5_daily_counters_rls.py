"""Row-level security on daily_counters.

Same policies as every other tenant table (ct2rl3sc4ty5): the tenant's own rows,
or an admin session. Skips the table if it does not exist.

Revision ID: dc2rl3ct4rs5
Revises: dc1ou2nt3rs4
"""

import sqlalchemy as sa
from alembic import op

revision = "dc2rl3ct4rs5"
down_revision = "dc1ou2nt3rs4"
branch_labels = None
depends_on = None

TABLES = ["daily_counters"]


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
