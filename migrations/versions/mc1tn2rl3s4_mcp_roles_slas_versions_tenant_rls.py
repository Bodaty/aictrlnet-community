"""MCP roles, role permissions, SLAs, SLA violations and workflow versions: forced row-level security.

The MCP tools read these by id with no tenant predicate: get_role returned any tenant's role and its
permissions, get_sla_status any tenant's SLA and its open violations, and the workflow-version tools any
tenant's stored definitions (RLS sweep 5 reader audit, 4 Dec 2026). The tools now filter by the caller's
tenant; this puts the policies under them.

Every table but mcp_role_permissions already carries a NOT NULL tenant_id. mcp_role_permissions takes its
role's tenant: backfilled, then copied by a trigger that reads the role under the writer's own policies,
so a permission for another tenant's role is refused. Rows whose role is gone get default-tenant. Counted
in the log.

Revision ID: mc1tn2rl3s4
Revises: rp1tn2rl3s4
"""

import logging

import sqlalchemy as sa
from alembic import op

revision = "mc1tn2rl3s4"
down_revision = "rp1tn2rl3s4"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

PERMISSIONS = "mcp_role_permissions"
TABLES = ["mcp_roles", PERMISSIONS, "mcp_slas", "mcp_sla_violations", "mcp_workflow_versions"]
TRIGGER = "mcp_role_permission_tenant_from_role"


def _count(bind, label: str, statement: str) -> int:
    n = bind.execute(sa.text(statement)).rowcount
    logger.info("mc1tn2rl3s4: %s: %s row(s)", label, n)
    print(f"mc1tn2rl3s4: {label}: {n} row(s)")
    return n


def backfill(bind) -> dict:
    """Give every permission row its role's tenant; returns the counts. Run as an admin session."""
    if "tenant_id" not in {c["name"] for c in sa.inspect(bind).get_columns(PERMISSIONS)}:
        op.add_column(PERMISSIONS, sa.Column("tenant_id", sa.String(), nullable=True))
    return {
        "from_role": _count(bind, "mcp_role_permissions traced to their role's tenant", f"""
            UPDATE {PERMISSIONS} p SET tenant_id = r.tenant_id FROM mcp_roles r
            WHERE p.tenant_id IS NULL AND r.id = p.role_id
        """),
        "default": _count(bind, "mcp_role_permissions with no role, given default-tenant",
                          f"UPDATE {PERMISSIONS} SET tenant_id = 'default-tenant' WHERE tenant_id IS NULL"),
    }


def _policies(table: str) -> None:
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


def upgrade():
    bind = op.get_bind()
    if not set(TABLES) <= set(sa.inspect(bind).get_table_names()):
        return

    # Every row: an admin setting for this transaction only, switched off again before the
    # policies are created.
    op.execute("SELECT set_config('app.is_admin', 'true', true)")
    backfill(bind)
    op.alter_column(PERMISSIONS, "tenant_id", nullable=False)
    op.create_index(f"idx_{PERMISSIONS}_tenant", PERMISSIONS, ["tenant_id"])

    op.execute(f"""
        CREATE OR REPLACE FUNCTION {TRIGGER}() RETURNS trigger AS $$
        BEGIN
            NEW.tenant_id := (SELECT tenant_id FROM mcp_roles WHERE id = NEW.role_id);
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
    """)
    op.execute(f"DROP TRIGGER IF EXISTS {PERMISSIONS}_tenant ON {PERMISSIONS}")
    op.execute(f"""
        CREATE TRIGGER {PERMISSIONS}_tenant BEFORE INSERT OR UPDATE OF role_id, tenant_id ON {PERMISSIONS}
        FOR EACH ROW EXECUTE FUNCTION {TRIGGER}()
    """)

    op.execute("SELECT set_config('app.is_admin', 'false', true)")
    for table in TABLES:
        _policies(table)


def downgrade():
    bind = op.get_bind()
    if not set(TABLES) <= set(sa.inspect(bind).get_table_names()):
        return
    op.execute("SELECT set_config('app.is_admin', 'true', true)")
    op.execute(f"DROP TRIGGER IF EXISTS {PERMISSIONS}_tenant ON {PERMISSIONS}")
    op.execute(f"DROP FUNCTION IF EXISTS {TRIGGER}()")
    for table in TABLES:
        op.execute(f"DROP POLICY IF EXISTS admin_bypass_{table} ON {table}")
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.drop_index(f"idx_{PERMISSIONS}_tenant", table_name=PERMISSIONS)
    op.drop_column(PERMISSIONS, "tenant_id")
    op.execute("SELECT set_config('app.is_admin', 'false', true)")
