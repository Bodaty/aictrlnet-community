"""MCP meters, idempotency keys and user roles: forced row-level security (RLS sweep 6, tranche 3).

mcp_meters, mcp_idempotency_keys and mcp_user_roles carried a tenant_id and no row-level security
(NO_FORCED_RLS, "legacy MCP tables, no RLS yet"). Each gets the usual policies (the tenant's own
rows, or an admin session) with FORCE, because hosted connects as the tables' owner. Every reader
and writer already runs in the MCP request's session, bound to the tenant it stamps.

Revision ID: mt3cm1rl3s4
Revises: ck1ow2nt3nt4
"""

import sqlalchemy as sa
from alembic import op

revision = "mt3cm1rl3s4"
down_revision = "ck1ow2nt3nt4"
branch_labels = None
depends_on = None

TABLES = ["mcp_meters", "mcp_idempotency_keys", "mcp_user_roles"]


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
