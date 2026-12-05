"""Resource pool configs: a tenant on every row, and forced row-level security.

resource_pool_configs had no tenant, and GET /resource-pools/configs listed every tenant's configs,
including the ones made at workflow creation and named after the workflow ("<name> Resource Pool"),
to any signed-in user (RLS sweep 5 reader audit, 4 Dec 2026). The table gets the usual policies (the
tenant's own rows, or an admin session), with FORCE because hosted connects as the table's owner. A
config name is now unique per tenant, not across the platform.

Backfill (approved by coordinator2, 4 Dec 2026): a config named "<workflow name> Resource Pool" takes
the tenant of the workflows with that name when they all belong to one tenant. Any other config
(made through the API, or a name that two tenants' workflows share) goes to default-tenant, counted.
Seen before the migration: hosted 19 configs, Beast live 5, the Studio 5.

Revision ID: rp1tn2rl3s4
Revises: td1ef2in3db4
"""

import logging

import sqlalchemy as sa
from alembic import op

revision = "rp1tn2rl3s4"
down_revision = "td1ef2in3db4"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

TABLE = "resource_pool_configs"
SUFFIX = " Resource Pool"
SESSION_TENANT = "current_setting('app.current_tenant_id', true)"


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


def _report(label: str, count: int) -> None:
    logger.info("rp1tn2rl3s4: %s: %s row(s)", label, count)
    print(f"rp1tn2rl3s4: {label}: {count} row(s)")


def backfill(bind) -> dict:
    """Stamp every config with a tenant; returns the counts. Run as an admin session."""
    if "tenant_id" not in {c["name"] for c in sa.inspect(bind).get_columns(TABLE)}:
        op.add_column(TABLE, sa.Column("tenant_id", sa.String(36), nullable=True))
    counts = {}
    counts["from_workflow"] = bind.execute(sa.text(f"""
        UPDATE {TABLE} c SET tenant_id = w.tenant_id
        FROM (SELECT name, min(tenant_id) AS tenant_id FROM workflow_definitions
              GROUP BY name HAVING count(DISTINCT tenant_id) = 1) w
        WHERE c.tenant_id IS NULL AND c.name = w.name || :suffix
    """), {"suffix": SUFFIX}).rowcount
    counts["default_tenant"] = bind.execute(sa.text(
        f"UPDATE {TABLE} SET tenant_id = 'default-tenant' WHERE tenant_id IS NULL")).rowcount
    _report("configs traced to their workflow's tenant", counts["from_workflow"])
    _report("configs with no traceable tenant, given default-tenant", counts["default_tenant"])
    return counts


def _name_unique_constraints(bind) -> list:
    return [u["name"] for u in sa.inspect(bind).get_unique_constraints(TABLE) if u["column_names"] == ["name"]]


def upgrade():
    bind = op.get_bind()
    if TABLE not in set(sa.inspect(bind).get_table_names()):
        return

    # Every tenant's rows: an admin setting for this transaction only, switched off again
    # before the policies are created.
    op.execute("SELECT set_config('app.is_admin', 'true', true)")
    backfill(bind)

    op.alter_column(TABLE, "tenant_id", nullable=False, server_default=sa.text(SESSION_TENANT))
    op.create_index(f"idx_{TABLE}_tenant", TABLE, ["tenant_id"])
    for name in _name_unique_constraints(bind):
        op.drop_constraint(name, TABLE, type_="unique")
    op.create_unique_constraint("uq_resource_pool_configs_tenant_name", TABLE, ["tenant_id", "name"])

    op.execute("SELECT set_config('app.is_admin', 'false', true)")
    _policies(TABLE)


def downgrade():
    bind = op.get_bind()
    if TABLE not in set(sa.inspect(bind).get_table_names()):
        return
    op.execute("SELECT set_config('app.is_admin', 'true', true)")
    shared = bind.execute(sa.text(
        f"SELECT count(*) FROM (SELECT name FROM {TABLE} GROUP BY name HAVING count(*) > 1) s")).scalar()
    if shared:
        raise RuntimeError(
            f"rp1tn2rl3s4: {shared} config name(s) are now used by more than one tenant; the platform-wide "
            "unique name can't be restored. Rename or delete them, then downgrade again.")
    op.execute(f"DROP POLICY IF EXISTS admin_bypass_{TABLE} ON {TABLE}")
    op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{TABLE} ON {TABLE}")
    op.execute(f"ALTER TABLE {TABLE} NO FORCE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {TABLE} DISABLE ROW LEVEL SECURITY")
    op.drop_constraint("uq_resource_pool_configs_tenant_name", TABLE, type_="unique")
    op.create_unique_constraint("resource_pool_configs_name_key", TABLE, ["name"])
    op.drop_index(f"idx_{TABLE}_tenant", table_name=TABLE)
    op.drop_column(TABLE, "tenant_id")
    op.execute("SELECT set_config('app.is_admin', 'false', true)")
