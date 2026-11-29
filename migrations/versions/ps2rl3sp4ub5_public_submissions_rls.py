"""Row-level security on public_submissions.

Same policies as every other tenant table (ct2rl3sc4ty5, di2rl3sp4ol5): the
tenant's own rows, or an admin session. Skips the table if it does not exist.

Revision ID: ps2rl3sp4ub5
Revises: ps1ub2sb3mt4
"""

import sqlalchemy as sa
from alembic import op

revision = "ps2rl3sp4ub5"
down_revision = "ps1ub2sb3mt4"
branch_labels = None
depends_on = None

TABLES = ["public_submissions"]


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
