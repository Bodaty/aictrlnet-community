"""MCP invocations belong to a tenant, under forced row-level security.

`mcp_invocations` had no tenant, so every reader of it (LLM recommendations, MCP metrics, the
load balancer, the SLA monitor, MCP performance analytics) saw every tenant's tool calls. Existing
rows take their server's tenant, else default-tenant.

Revision ID: mi1te2na3nt4
Revises: ps3ck4ey5re6
"""

import sqlalchemy as sa
from alembic import op

revision = "mi1te2na3nt4"
down_revision = "ps3ck4ey5re6"
branch_labels = None
depends_on = None

TABLE = "mcp_invocations"


def upgrade():
    connection = op.get_bind()
    columns = {c["name"] for c in sa.inspect(connection).get_columns(TABLE)}
    if "tenant_id" not in columns:
        op.add_column(TABLE, sa.Column("tenant_id", sa.String(100), nullable=True))
        op.create_index(f"ix_{TABLE}_tenant_id", TABLE, ["tenant_id"])

    op.execute("SELECT set_config('app.is_admin', 'true', true)")
    op.execute(f"""
        UPDATE {TABLE} i SET tenant_id = s.tenant_id
        FROM mcp_servers s
        WHERE s.id = i.server_id AND i.tenant_id IS NULL AND s.tenant_id IS NOT NULL
    """)
    op.execute(f"UPDATE {TABLE} SET tenant_id = 'default-tenant' WHERE tenant_id IS NULL")
    op.alter_column(TABLE, "tenant_id", nullable=False)

    op.execute(f"ALTER TABLE {TABLE} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {TABLE} FORCE ROW LEVEL SECURITY")
    op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{TABLE} ON {TABLE}")
    op.execute(f"""
        CREATE POLICY tenant_isolation_{TABLE} ON {TABLE}
        FOR ALL
        USING (tenant_id::text = current_setting('app.current_tenant_id', true))
        WITH CHECK (tenant_id::text = current_setting('app.current_tenant_id', true))
    """)
    op.execute(f"DROP POLICY IF EXISTS admin_bypass_{TABLE} ON {TABLE}")
    op.execute(f"""
        CREATE POLICY admin_bypass_{TABLE} ON {TABLE}
        FOR ALL
        USING (coalesce(nullif(current_setting('app.is_admin', true), ''), 'false')::boolean)
    """)


def downgrade():
    op.execute(f"DROP POLICY IF EXISTS admin_bypass_{TABLE} ON {TABLE}")
    op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{TABLE} ON {TABLE}")
    op.execute(f"ALTER TABLE {TABLE} NO FORCE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {TABLE} DISABLE ROW LEVEL SECURITY")
    op.drop_index(f"ix_{TABLE}_tenant_id", table_name=TABLE)
    op.drop_column(TABLE, "tenant_id")
