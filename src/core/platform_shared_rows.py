"""Platform-shared rows under forced row-level security.

A table that holds both tenants' own rows and rows the platform shares with every tenant (a model
catalog, built-in rules) keeps the shared rows under one tenant id, ``system``. Every tenant reads them
through one SELECT-only policy; only an admin session writes them, because the tenant policy's WITH
CHECK admits a tenant's own id alone. Decided by Bobby, 4 Dec 2026 (RLS sweep 5): this is the one
pattern for platform-shared rows.

Migrations call these after the table's tenant policies exist. The care gap measures
(clinical_quality_measures, migration cg5rl6sc7ty8) already had this shape under their own policy name.
"""

SYSTEM_TENANT = "system"

# Set in adapter credentials resolved from a 'system' row on hosted (nodes.template_utils): the key is
# the platform's, so the adapter limits it as it limits the platform's environment key.
PLATFORM_KEY = "_platform_key"


def is_platform_tenant(tenant_id) -> bool:
    """The ``system`` tenant holds the platform's shared rows: no users, no plan, no schedules.

    It is a tenants row (rows reference it), so anything that walks every tenant, lists tenants, puts
    a user in one, or runs a request as one must leave it out: a session bound to ``system`` writes
    platform rows under the tenant policy.
    """
    return str(tenant_id or "") == SYSTEM_TENANT


def real_tenants(column):
    """A filter keeping ``system`` out of a query over tenants: ``.where(real_tenants(Tenant.id))``."""
    return column != SYSTEM_TENANT


async def write_as_platform(session) -> None:
    """Let a request session write ``system`` rows, which its tenant policy refuses.

    Ends the session's current transaction; every transaction it begins afterwards runs as an admin
    session (core.database applies ``is_admin`` at each transaction begin) until the session closes.
    The caller has already checked the principal may write platform rows (a platform superuser).
    """
    await session.commit()
    session.info["is_admin"] = True


def shared_read_policy_name(table: str) -> str:
    return f"platform_shared_read_{table}"


def create_shared_reads(op, table: str) -> None:
    """Let every tenant read the table's ``system`` rows; nothing else changes."""
    name = shared_read_policy_name(table)
    op.execute(f"DROP POLICY IF EXISTS {name} ON {table}")
    op.execute(f"CREATE POLICY {name} ON {table} FOR SELECT USING (tenant_id = '{SYSTEM_TENANT}')")


def drop_shared_reads(op, table: str) -> None:
    op.execute(f"DROP POLICY IF EXISTS {shared_read_policy_name(table)} ON {table}")
