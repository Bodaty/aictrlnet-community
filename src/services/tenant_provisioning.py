"""A tenant of its own for each hosted signup (tenant-per-signup plan, Task 8).

On hosted (``get_deployment_type() == "cloud"``) every signup used to join
``default-tenant``, where row-level security separates no one, so one customer
could see another's workflows. Each hosted signup now gets a new tenant and
is its administrator. Self-hosted installs keep one tenant, unchanged.
"""

import uuid
from typing import Awaitable, Callable, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

# Light imports only: Enterprise registers its hook while its config loads.
from core.tenant_context import DEFAULT_TENANT_ID, set_current_tenant_id

ProvisioningHook = Callable[[AsyncSession, str, str], Awaitable[None]]
_HOOKS: List[ProvisioningHook] = []


def register_tenant_provisioning_hook(hook: ProvisioningHook) -> None:
    """Run ``hook(db, tenant_id, owner_user_id)`` for each new signup tenant."""
    if hook not in _HOOKS:
        _HOOKS.append(hook)


def signup_gets_own_tenant() -> bool:
    from core.config import get_deployment_type

    return get_deployment_type() == "cloud"


async def provision_signup_tenant(
    db: AsyncSession, *, owner_user_id: str, owner_email: str, display_name: Optional[str] = None
) -> str:
    """Create the signup's tenant, bind ``db`` to it, and run the hooks. Returns its id.

    Call it before adding the user, on a session with no open transaction: the
    binding (which the RLS ``WITH CHECK`` on the new rows needs) applies from
    the next transaction. It does not commit; the caller commits the tenant,
    the user and the trial in one transaction.
    """
    from core.database import bind_session_tenant
    from models.tenant import Tenant

    if db.in_transaction():
        await db.commit()
    tenant_id = str(uuid.uuid4())
    bind_session_tenant(db, tenant_id)
    set_current_tenant_id(tenant_id)
    db.add(Tenant(
        id=tenant_id,
        name=f"t-{tenant_id[:12]}",
        display_name=(display_name or owner_email)[:256],
        status="trial",
        is_default=False,
        settings={},
        config={},
        tenant_metadata={"created_by": "signup", "owner_user_id": owner_user_id},
    ))
    await db.flush()
    for hook in _HOOKS:
        await hook(db, tenant_id, owner_user_id)
    return tenant_id


async def tenant_for_signup(
    db: AsyncSession, *, owner_user_id: str, owner_email: str, display_name: Optional[str] = None
) -> str:
    """The tenant a new account joins: its own on hosted, the default one otherwise.

    Either way ``db`` and the request are bound to it, so the signup's writes
    name their tenant rather than lean on a fallback.
    """
    if not signup_gets_own_tenant():
        from core.database import bind_session_tenant

        # The connection default is already default-tenant, so the binding
        # changes nothing at the database for an open transaction.
        bind_session_tenant(db, DEFAULT_TENANT_ID)
        set_current_tenant_id(DEFAULT_TENANT_ID)
        return DEFAULT_TENANT_ID
    return await provision_signup_tenant(
        db, owner_user_id=owner_user_id, owner_email=owner_email, display_name=display_name
    )
