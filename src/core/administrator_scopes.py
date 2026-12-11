"""Administrator scopes go only to a tenant's administrator (fix-queue row of 1 Dec 2026).

A key or token may carry a scope in ``mcp_server.scopes.ADMINISTRATOR_SCOPES`` only when its
holder administers their tenant (``core.iam_access.is_tenant_admin``). Every way a scope is
handed out asks here: API keys (create and update refuse; regenerate drops them), OAuth consent
and client_credentials tokens (dropped, so the grant is narrower, RFC 6749 section 3.3). The
tools check again when they run, so a key from before this rule still does nothing more.
"""

import logging
from typing import Any, Iterable, List, Optional, Tuple

from core.iam_access import is_tenant_admin
from core.user_utils import get_safe_user_id
from mcp_server.scopes import ADMINISTRATOR_SCOPES

_audit = logging.getLogger("aictrlnet.audit.scopes")


def administrator_scopes_in(scopes: Optional[Iterable[str]]) -> List[str]:
    """The administrator scopes among ``scopes``, sorted."""
    return sorted({s for s in (scopes or []) if s in ADMINISTRATOR_SCOPES})


async def scopes_for_holder(
    db, holder: Any, tenant_id: Optional[str], scopes: Optional[Iterable[str]],
) -> Tuple[List[str], List[str]]:
    """(kept, withheld): ``scopes`` less the administrator scopes ``holder`` may not carry in
    ``tenant_id``. Order is kept."""
    scopes = list(scopes or [])
    wanted = administrator_scopes_in(scopes)
    if not wanted or await is_tenant_admin(db, holder, tenant_id):
        return scopes, []
    return [s for s in scopes if s not in ADMINISTRATOR_SCOPES], wanted


def record_withheld(holder: Any, tenant_id: Optional[str], withheld: List[str], where: str) -> None:
    """The audit line for scopes withheld from a holder who isn't their tenant's administrator."""
    _audit.warning(
        "administrator scopes withheld: user=%s tenant=%s scopes=%s at=%s "
        "reason=holder is not the tenant's administrator",
        get_safe_user_id(holder), tenant_id, ",".join(withheld), where,
    )
