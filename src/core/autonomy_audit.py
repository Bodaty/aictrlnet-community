"""One audit row for every change to an autonomy dial or its lock.

The dial (and, for a workflow, its lock) decides how much runs without a person, so who moved
it, when, and from what to what must be on the record. Before this, the autonomy PUTs, the MCP
tools and onboarding wrote the new value with a bulk update and kept nothing: no audit row and
no version row (14 Dec 2026, Beast: four workflows locked through the app left only access-log
lines).

``audit_autonomy_change`` adds an ``ai_audit_logs`` row to the caller's own session, so it
commits with the change or not at all. Action ``autonomy.<scope>.changed``; details hold the
scope, target, the values before and after, which of them changed and the path it came through.
Community alone has no audit table: the change is logged as a warning line instead.
"""

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

SCOPES = ("organization", "department", "workflow", "agent")


def audit_autonomy_change(db: Any, *, scope: str, target_id: Any, tenant_id: Optional[str],
                          actor_id: Optional[str], before: Dict[str, Any], after: Dict[str, Any],
                          via: str) -> bool:
    """Add the audit row for one target's change to ``db`` (the caller commits). Returns whether
    a row was added. A missing tenant is refused: the row must belong to a tenant."""
    if scope not in SCOPES:
        raise ValueError(f"unknown autonomy scope {scope!r}")
    if not tenant_id:
        raise ValueError("an autonomy change needs a tenant for its audit row")
    changed = sorted(k for k in after if before.get(k) != after.get(k))
    try:
        from aictrlnet_business.models.ai_governance_complete import AIAuditLog
    except ImportError:
        logger.warning("autonomy %s %s changed by %s via %s: %s -> %s (Community alone keeps no audit table)",
                       scope, target_id, actor_id, via, before, after)
        return False
    db.add(AIAuditLog(
        tenant_id=str(tenant_id),
        action=f"autonomy.{scope}.changed",
        user_id=str(actor_id) if actor_id else None,
        workflow_id=str(target_id) if scope == "workflow" else None,
        status="success",
        details={"scope": scope, "target_id": str(target_id), "before": before, "after": after,
                 "changed": changed, "via": via},
    ))
    return True
