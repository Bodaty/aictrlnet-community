"""Who an IAM caller is, for the per-tenant, per-owner IAM rules (G45).

IAM agents belong to a tenant (row-level security keeps every tenant to its
own) and, unless they are the tenant's system agents, to an owner:

- member        : sees their own agents and the tenant's system agents (no
                  owner); sends, heartbeats and updates only as their own.
- tenant admin  : sees and acts as every agent in the tenant.
- superuser     : the same, in whichever tenant they act in.

Community has no tenant-administrator role. A higher edition contributes one
with ``register_tenant_admin_check`` (Enterprise: ``tenant_users.role ==
'admin'``), lists its holders with ``register_tenant_admin_lister``, and grants
it with ``register_tenant_admin_grant``. The shared
default tenant holds every self-signup and has no single owner, so nobody but a
superuser administers it.
"""

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, List, Optional

from sqlalchemy import select

from core.tenant_context import DEFAULT_TENANT_ID
from core.user_utils import get_safe_attr, get_safe_user_id
from core.exceptions import InvalidRequest

# Where existing agents with no knowable owner were parked by the G45
# migration. No user, signup or session holds this tenant, so RLS hides the
# rows from everyone but the admin bypass.
IAM_UNOWNED_TENANT = "iam-unowned"

# Ids the auth layer substitutes when it cannot resolve a real user; they are
# no identity, never an owner (same set as core/mcp_access.py).
_SENTINEL_IDS = {"unknown", "anonymous", "none", ""}

TenantAdminCheck = Callable[[Any, str, str], Awaitable[bool]]
_TENANT_ADMIN_CHECKS: List[TenantAdminCheck] = []


def register_tenant_admin_check(check: TenantAdminCheck) -> None:
    """Contribute a ``check(db, user_id, tenant_id) -> bool`` for tenant administrators."""
    if check not in _TENANT_ADMIN_CHECKS:
        _TENANT_ADMIN_CHECKS.append(check)


TenantAdminLister = Callable[[Any, str], Awaitable[Iterable[Any]]]
_TENANT_ADMIN_LISTERS: List[TenantAdminLister] = []


def register_tenant_admin_lister(lister: TenantAdminLister) -> None:
    """Contribute a ``lister(db, tenant_id) -> user ids`` naming every holder of the role
    ``register_tenant_admin_check`` reads, so background work can reach them."""
    if lister not in _TENANT_ADMIN_LISTERS:
        _TENANT_ADMIN_LISTERS.append(lister)


async def tenant_admin_ids(db, tenant_id: Optional[str]) -> List[str]:
    """Every active administrator of ``tenant_id``, for background work that has to tell one:
    the tenant's own active superusers, and the edition's tenant administrators (Enterprise:
    ``tenant_users`` admins). ``db`` must see the users table across tenants (a system session),
    because a tenant administrator's home tenant can be another one."""
    from models.user import User

    tid = str(tenant_id) if tenant_id else None
    if not tid:
        return []
    ids = {str(uid) for uid in (await db.execute(select(User.id).where(
        User.tenant_id == tid, User.is_superuser.is_(True), User.is_active.is_(True)))).scalars()}
    if tid != DEFAULT_TENANT_ID:
        for lister in _TENANT_ADMIN_LISTERS:
            ids.update(str(uid) for uid in await lister(db, tid))
    return sorted(ids)


TenantAdminGrant = Callable[[Any, str, str], Awaitable[None]]
_TENANT_ADMIN_GRANTS: List[TenantAdminGrant] = []


class TenantAdminUnavailable(RuntimeError):
    """This edition has no tenant-administrator role to grant."""


def register_tenant_admin_grant(grant: TenantAdminGrant) -> None:
    """Contribute a ``grant(db, user_id, tenant_id)`` that makes a user the tenant's
    administrator, the role ``register_tenant_admin_check`` reads."""
    if grant not in _TENANT_ADMIN_GRANTS:
        _TENANT_ADMIN_GRANTS.append(grant)


def tenant_admin_role_available() -> bool:
    return bool(_TENANT_ADMIN_GRANTS)


async def grant_tenant_admin(db, user_id: Any, tenant_id: Optional[str]) -> None:
    """Make ``user_id`` an administrator of ``tenant_id`` through the edition's role.

    Never by making a superuser: a superuser administers every tenant. Raises
    ``TenantAdminUnavailable`` where the edition has no such role (Community, Business)
    and ``ValueError`` for the shared default tenant or a missing id.
    """
    uid = _clean_id(user_id)
    tid = str(tenant_id) if tenant_id else None
    if not uid or not tid or tid == DEFAULT_TENANT_ID:
        raise InvalidRequest("a tenant administrator needs a user and a tenant other than the shared default")
    if not _TENANT_ADMIN_GRANTS:
        raise TenantAdminUnavailable("this edition has no tenant administrator role")
    for grant in _TENANT_ADMIN_GRANTS:
        await grant(db, uid, tid)


@dataclass(frozen=True)
class IAMCaller:
    """The principal the IAM service scopes agents and their messages to."""

    user_id: Optional[str] = None
    tenant_id: Optional[str] = None
    is_superuser: bool = False
    is_tenant_admin: bool = False

    @property
    def sees_all(self) -> bool:
        return self.is_superuser or self.is_tenant_admin


def _clean_id(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    value = str(raw)
    return None if value.strip().lower() in _SENTINEL_IDS else value


async def _is_tenant_admin(db, user_id: Optional[str], tenant_id: Optional[str]) -> bool:
    if not user_id or not tenant_id or tenant_id == DEFAULT_TENANT_ID:
        return False
    for check in _TENANT_ADMIN_CHECKS:
        if await check(db, user_id, tenant_id):
            return True
    return False


async def is_tenant_admin(db, current_user: Any, tenant_id: Optional[str]) -> bool:
    """True when ``current_user`` may administer ``tenant_id``: a platform superuser, or an
    administrator of that tenant in an edition that has the role (Enterprise: ``tenant_users``).

    Reads no role off the principal: ``User`` has none. ``current_user`` is a ``User`` row or the
    dict the auth layer builds from one (``is_admin`` there is the superuser alias). Nobody but a
    superuser administers the shared default tenant.
    """
    if get_safe_attr(current_user, "is_superuser", False) or get_safe_attr(current_user, "is_admin", False):
        return True
    user_id = _clean_id(get_safe_user_id(current_user) or get_safe_attr(current_user, "sub"))
    return await _is_tenant_admin(db, user_id, str(tenant_id) if tenant_id else None)


async def _caller(db, user_id: Optional[str], tenant_id: Optional[str], is_superuser: bool) -> IAMCaller:
    return IAMCaller(
        user_id=user_id,
        tenant_id=tenant_id,
        is_superuser=is_superuser,
        is_tenant_admin=not is_superuser and await _is_tenant_admin(db, user_id, tenant_id),
    )


async def iam_caller(db, current_user: Any) -> IAMCaller:
    """The caller behind a request: a User object or the dict Business/Enterprise pass.

    The tenant is the one the session acts in (what RLS checks), not the user's
    recorded tenant: an OAuth client token can act in another tenant, and an
    administrator of their home tenant is not one there.
    """
    from core.database import session_tenant

    user_id = _clean_id(get_safe_user_id(current_user) or get_safe_attr(current_user, "sub"))
    tenant = session_tenant(db) if db is not None else get_safe_attr(current_user, "tenant_id")
    # is_admin is the dict shape's alias; mirrors core/mcp_access.mcp_caller.
    is_super = bool(
        get_safe_attr(current_user, "is_superuser", False)
        or get_safe_attr(current_user, "is_admin", False)
    )
    return await _caller(db, user_id if user_id else None, str(tenant) if tenant else None,
                         is_super and user_id is not None)


async def iam_caller_for_user(db, user_id: Any, tenant_id: Optional[str]) -> IAMCaller:
    """The caller for a run started by ``user_id`` (nodes and background work)."""
    from models.user import User

    uid = _clean_id(user_id)
    is_super = False
    if uid:
        is_super = bool(await db.scalar(select(User.is_superuser).where(User.id == uid)))
    return await _caller(db, uid, str(tenant_id) if tenant_id else None, is_super)
