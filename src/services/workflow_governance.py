"""Q/G/S/M at workflow creation, failing closed.

Business and Enterprise attach Quality, Governance, Security and Monitoring metadata to every
workflow before it is saved (aictrlnet_business.services.qgsm). Community has no Q/G/S/M, so a save
there proceeds ungoverned by design.

Everywhere else a failure refuses the save (Bobby, 5 Dec 2026; .claude/plans/governance-fail-closed.md).
Six creation paths used to catch every exception, log "non-critical" and save the workflow anyway.
Only the absence of the Business package counts as Community: an ImportError raised *inside*
Q/G/S/M on Business is a defect, and it refuses the save like any other failure.
"""

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

REFUSED_DETAIL = "Governance (Q/G/S/M) could not be applied, so the workflow was not saved."

_BUSINESS_PACKAGES = ("aictrlnet_business", "aictrlnet_business.services", "aictrlnet_business.services.qgsm")


class GovernanceUnavailable(RuntimeError):
    """Q/G/S/M could not be applied on an edition that has it; the caller must not save."""


async def apply_governance(
    workflow: Dict[str, Any],
    *,
    context: Optional[Dict[str, Any]] = None,
    db: Any = None,
) -> Dict[str, Any]:
    """Return ``workflow`` with Q/G/S/M applied, unchanged on Community, or raise GovernanceUnavailable."""
    try:
        from aictrlnet_business.services.qgsm import apply_qgsm_dynamic
    except ModuleNotFoundError as exc:
        if exc.name in _BUSINESS_PACKAGES:
            return workflow  # Community edition: no Q/G/S/M, by design
        logger.error(f"Q/G/S/M import failed on an edition that has it: {exc!r}")
        raise GovernanceUnavailable(REFUSED_DETAIL) from exc
    except Exception as exc:
        logger.error(f"Q/G/S/M import failed: {exc!r}")
        raise GovernanceUnavailable(REFUSED_DETAIL) from exc

    try:
        return await apply_qgsm_dynamic(workflow, context=context, edition="business", db=db)
    except Exception as exc:
        logger.error(f"Q/G/S/M could not be applied; refusing the save ({type(exc).__name__}): {exc}")
        raise GovernanceUnavailable(REFUSED_DETAIL) from exc


def register_governance_handler(app) -> None:
    """Answer GovernanceUnavailable with 503 on every route, whatever path raised it.

    Template instantiation alone has eight callers (solutions, agent automation, MCP, the
    template and workflow endpoints); one handler per edition app covers them all.
    """
    from fastapi.responses import JSONResponse

    async def _refused(request, exc):
        return JSONResponse(status_code=503, content={"detail": str(exc) or REFUSED_DETAIL})

    app.add_exception_handler(GovernanceUnavailable, _refused)
