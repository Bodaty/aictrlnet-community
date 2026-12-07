"""On hosted, a superuser's saved Claude key is that superuser's own, not the platform's.

ac1tn2rl3s4 made every adapter config a superuser had saved with no tenant a platform key, tenant
'system', which every tenant falls back to (D1(a), 4 Dec 2026). On hosted that would include Bobby's
own Claude key, saved before keys had tenants. Bobby, 6 Dec 2026: "keep my Claude key private". So on
hosted, a superuser's 'system' row of adapter type claude goes to that superuser's tenant (default-tenant
when the superuser has none). Every other platform key stays shared, and self-hosted is unchanged.

A one-off: a key is saved as the platform's only when its saver asks (``shared``), so a key Bobby saves
again stays his. Hosted is detected as ok1ky2en3cr4 does: Cloud Run sets K_SERVICE on the service and
CLOUD_RUN_JOB on the seed job that runs migrations; DEPLOYMENT_TYPE is not set there.

Revision ID: ck1ow2nt3nt4
Revises: ro1wn2hb3t4
"""

import logging
import os

import sqlalchemy as sa
from alembic import op

from core.platform_shared_rows import SYSTEM_TENANT

revision = "ck1ow2nt3nt4"
down_revision = "ro1wn2hb3t4"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

ADAPTER_TYPE = "claude"


def _hosted() -> bool:
    return bool(os.getenv("K_SERVICE") or os.getenv("CLOUD_RUN_JOB")
                or (os.getenv("DEPLOYMENT_TYPE") or "").strip().lower() == "cloud")


def move(bind, hosted: bool) -> dict:
    """Move each superuser's 'system' Claude row to the superuser's tenant; returns the counts. Run on
    an admin connection (the tenant policy hides 'system' rows from every other)."""
    if not hosted:
        return {"moved": 0, "moved_to_default_tenant": 0}
    moved = bind.execute(sa.text("""
        UPDATE adapter_configs c SET tenant_id = coalesce(u.tenant_id, 'default-tenant')
        FROM users u
        WHERE u.id::text = c.user_id AND u.is_superuser
          AND c.tenant_id = :system AND c.adapter_type = :adapter
        RETURNING c.tenant_id"""), {"system": SYSTEM_TENANT, "adapter": ADAPTER_TYPE}).scalars().all()
    counts = {"moved": len(moved), "moved_to_default_tenant": sum(1 for t in moved if t == "default-tenant")}
    message = (f"ck1ow2nt3nt4: superusers' Claude keys moved from 'system' to their own tenant: "
               f"{counts['moved']} row(s), {counts['moved_to_default_tenant']} of them to default-tenant")
    logger.info(message)
    print(message)
    return counts


def upgrade():
    bind = op.get_bind()
    if "adapter_configs" not in sa.inspect(bind).get_table_names():
        return
    op.execute("SELECT set_config('app.is_admin', 'true', true)")
    move(bind, _hosted())
    op.execute("SELECT set_config('app.is_admin', 'false', true)")


def downgrade():
    """Nothing: which row was the platform's before is not kept, and making a private key shared
    again is not something a downgrade should do."""
