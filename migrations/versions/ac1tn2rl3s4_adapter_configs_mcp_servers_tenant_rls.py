"""Adapter configs and MCP servers: a tenant on every row, platform rows shared, forced row-level security.

Both tables held rows with no tenant, on purpose, and were kept out of row-level security for it
(i3m6rlsparity01; RLS sweep 5 audit, 4 Dec 2026):

- adapter_configs: every default-tenant user's saved credentials were stored with a NULL tenant
  (create_config, llm.org_keys.credential_tenant, ok1ky2en3cr4), and the credential resolver's shared
  step read NULL or 'default-tenant' rows as every tenant's fallback key; on the hosted service only
  the NULL rows a platform superuser saved. A row was one user's key and every tenant's fallback at
  once.
- mcp_servers: the platform's own MCP transport (aictrlnet-mcp-transport, g9i3selfmcp01 and
  seed_llm_catalog.py) and the demonstration servers had no tenant; a user with no tenant registered
  one with none.

Platform-shared rows carry tenant_id 'system', which every tenant reads through one SELECT-only
policy (core.platform_shared_rows) and only admin sessions write (Bobby, 4 Dec 2026, final). Decided
for this table (D1(a), coordinator2, 4 Dec 2026): a NULL adapter config a superuser saved is the
platform's shared key and becomes 'system'; every other NULL row is its user's own and takes the
user's tenant (default-tenant for a default-tenant user).

Backfill, each step counted in the log:
- adapter_configs: NULL saved by a superuser: 'system'; other NULL: the user's tenant, else
  default-tenant.
- mcp_servers: aictrlnet-mcp-transport: 'system'; NULL with an owner: the owner's tenant, else
  default-tenant; other NULL (the demonstration servers): default-tenant. Their removal stays with
  remove_demo_seed_rows.py; a migration deletes nothing.
Seen before the migration (pr5-counts.sql, coordinator2, 4 Dec 2026): Beast live 9 adapter configs (1
NULL saved by a superuser, an email_adapter row no send reads; 8 in one tenant) and 3 servers (the
platform transport and the 2 demonstration servers); the Studio 0 adapter configs and the transport.

Revision ID: ac1tn2rl3s4
Revises: mc1tn2rl3s4
"""

import logging

import sqlalchemy as sa
from alembic import op

from core.platform_shared_rows import SYSTEM_TENANT, create_shared_reads, drop_shared_reads

revision = "ac1tn2rl3s4"
down_revision = "mc1tn2rl3s4"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

TABLES = ("adapter_configs", "mcp_servers")
SESSION_TENANT = "current_setting('app.current_tenant_id', true)"
# mcp_servers: a row written with no tenant bound is the platform's. Only an admin or migration
# connection has none (application connections start on default-tenant), and the tenant policy
# refuses 'system' to every other session. The Enterprise migration g9i3selfmcp01 seeds the platform
# transport that way on a fresh database, after this one.
PLATFORM_DEFAULT = f"coalesce(nullif({SESSION_TENANT}, ''), '{SYSTEM_TENANT}')"
DEFAULTS = {"adapter_configs": SESSION_TENANT, "mcp_servers": PLATFORM_DEFAULT}
LENGTHS = {"adapter_configs": 36, "mcp_servers": 64}
SELF_SERVER_ID = "aictrlnet-mcp-transport"


def _count(bind, label: str, statement: str, **params) -> int:
    n = bind.execute(sa.text(statement), params).rowcount
    logger.info("ac1tn2rl3s4: %s: %s row(s)", label, n)
    print(f"ac1tn2rl3s4: {label}: {n} row(s)")
    return n


def backfill(bind, present) -> dict:
    """Stamp every row with a tenant; returns the counts. Run as an admin session."""
    counts = {}
    if "adapter_configs" in present:
        counts["configs_shared"] = _count(
            bind, "adapter_configs saved by a superuser with no tenant, the platform's shared keys: 'system'", """
            UPDATE adapter_configs c SET tenant_id = :system
            FROM users u WHERE u.id::text = c.user_id AND c.tenant_id IS NULL AND u.is_superuser""",
            system=SYSTEM_TENANT)
        counts["configs_own"] = _count(
            bind, "other adapter_configs with no tenant, given their user's tenant", """
            UPDATE adapter_configs c SET tenant_id = coalesce(u.tenant_id, 'default-tenant')
            FROM users u WHERE u.id::text = c.user_id AND c.tenant_id IS NULL""")
        counts["configs_default"] = _count(
            bind, "adapter_configs with no tenant and no user, given default-tenant",
            "UPDATE adapter_configs SET tenant_id = 'default-tenant' WHERE tenant_id IS NULL")
    if "mcp_servers" in present:
        counts["self"] = _count(
            bind, "the platform's own MCP transport: 'system'",
            "UPDATE mcp_servers SET tenant_id = :system WHERE id = :self",
            system=SYSTEM_TENANT, self=SELF_SERVER_ID)
        counts["servers_owner"] = _count(
            bind, "mcp_servers with no tenant, given their owner's tenant", """
            UPDATE mcp_servers s SET tenant_id = coalesce(u.tenant_id, 'default-tenant')
            FROM users u WHERE u.id::text = s.owner_user_id AND s.tenant_id IS NULL""")
        counts["servers_default"] = _count(
            bind, "other mcp_servers with no tenant (the demonstration servers), given default-tenant",
            "UPDATE mcp_servers SET tenant_id = 'default-tenant' WHERE tenant_id IS NULL")
    return counts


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
    present = [t for t in TABLES if t in sa.inspect(bind).get_table_names()]
    if not present:
        return

    # Every row: an admin setting for this transaction only, switched off again before the
    # policies are created.
    op.execute("SELECT set_config('app.is_admin', 'true', true)")
    backfill(bind, present)
    for table in present:
        op.alter_column(table, "tenant_id", existing_type=sa.String(LENGTHS[table]), nullable=False,
                        server_default=sa.text(DEFAULTS[table]))
        if f"idx_{table}_tenant" not in {i["name"] for i in sa.inspect(bind).get_indexes(table)}:
            op.create_index(f"idx_{table}_tenant", table, ["tenant_id"])
    op.execute("SELECT set_config('app.is_admin', 'false', true)")

    for table in present:
        _policies(table)
        create_shared_reads(op, table)


def downgrade():
    """Lift the policies and the NOT NULL. The rows keep their tenants: the NULL meaning (a
    default-tenant row doubling as every tenant's fallback) is not restored."""
    bind = op.get_bind()
    present = [t for t in TABLES if t in sa.inspect(bind).get_table_names()]
    op.execute("SELECT set_config('app.is_admin', 'true', true)")
    for table in present:
        drop_shared_reads(op, table)
        op.execute(f"DROP POLICY IF EXISTS admin_bypass_{table} ON {table}")
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{table} ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
        op.alter_column(table, "tenant_id", existing_type=sa.String(LENGTHS[table]), nullable=True, server_default=None)
        if f"idx_{table}_tenant" in {i["name"] for i in sa.inspect(bind).get_indexes(table)}:
            op.drop_index(f"idx_{table}_tenant", table_name=table)
    op.execute("SELECT set_config('app.is_admin', 'false', true)")
