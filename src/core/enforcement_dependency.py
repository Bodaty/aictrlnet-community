"""FastAPI dependencies for license enforcement.

Provides reusable Depends() wrappers around LicenseEnforcer
so endpoints can enforce usage limits declaratively.
"""

import logging
from typing import Optional

from fastapi import Depends, HTTPException, Response
from sqlalchemy.ext.asyncio import AsyncSession

from core.database import get_db
from core.dependencies import get_current_user_safe
from core.config import get_deployment_type, get_settings, plan_limits_enforced
from core.enforcement_simple import (
    LicenseEnforcer,
    LimitType,
    EnforcementMode,
    LimitExceededException,
)
from core.user_utils import get_safe_attr

logger = logging.getLogger(__name__)

# Default enforcement mode per edition
_EDITION_ENFORCEMENT = {
    "community": EnforcementMode.SOFT,
    "business": EnforcementMode.STRICT,
    "enterprise": EnforcementMode.STRICT,
}


# Limits the hosted service enforces (plan D4). API calls, storage and
# sessions have no trustworthy per-tenant counter yet (gap G87).
_HOSTED_ENFORCED = frozenset({
    LimitType.WORKFLOWS,
    LimitType.EXECUTIONS,
    LimitType.USERS,
    LimitType.AGENTS,
    LimitType.ADAPTERS,
})

# Limits a self-hosted install has never enforced: workflows and executions
# went through the old enforcer, which was in NONE mode unless
# DEPLOYMENT_TYPE was set, and adapters were never checked.
_SELF_HOSTED_UNENFORCED = frozenset({
    LimitType.WORKFLOWS,
    LimitType.EXECUTIONS,
    LimitType.ADAPTERS,
})


def _get_enforcement_mode() -> EnforcementMode:
    settings = get_settings()
    edition = getattr(settings, "EDITION", "community").lower()
    return _EDITION_ENFORCEMENT.get(edition, EnforcementMode.SOFT)


def resolve_mode(limit_type: LimitType) -> EnforcementMode:
    """How strictly ``limit_type`` is enforced on this deployment.

    Hosted (``get_deployment_type() == "cloud"``) with PLAN_LIMITS_ENFORCED on
    is STRICT for every limit it enforces and NONE for the rest. Otherwise,
    self-hosted and hosted with the switch off alike, it is what it was before
    Phase C: workflows, executions and adapters are not enforced, and every
    other limit takes the deployment edition's mode. An explicit DEPLOYMENT_TYPE=test made the old
    enforcer SOFT, and still does for the limits it covered.
    """
    deployment = get_deployment_type()
    if deployment == "cloud" and plan_limits_enforced():
        return EnforcementMode.STRICT if limit_type in _HOSTED_ENFORCED else EnforcementMode.NONE
    if limit_type in _SELF_HOSTED_UNENFORCED:
        if deployment == "test" and limit_type != LimitType.ADAPTERS:
            return EnforcementMode.SOFT
        return EnforcementMode.NONE
    return _get_enforcement_mode()


async def enforce_limit(db: AsyncSession, tenant_id: Optional[str], limit_type: LimitType,
                        increment: int = 1) -> dict:
    """Check ``limit_type`` for ``tenant_id``; 402 when STRICT and over the limit.

    For endpoints that are also called in-process (the LLM workflow tool calls
    the REST execute function directly), where a ``Depends`` would not run.
    """
    mode = resolve_mode(limit_type)
    if mode == EnforcementMode.NONE:
        return {"allowed": True}
    enforcer = LicenseEnforcer(db, mode=mode)
    try:
        return await enforcer.check_limit(tenant_id=tenant_id, limit_type=limit_type, increment=increment)
    except LimitExceededException as exc:
        raise HTTPException(status_code=402, detail=exc.detail)


class EnforceLimitDep:
    """Callable dependency that checks a specific limit type.

    Usage in an endpoint:
        @router.post("/agents")
        async def create_agent(
            ...,
            _limit=Depends(EnforceLimitDep(LimitType.AGENTS)),
        ):
    """

    def __init__(self, limit_type: LimitType, increment: int = 1):
        self.limit_type = limit_type
        self.increment = increment

    async def __call__(
        self,
        response: Response,
        db: AsyncSession = Depends(get_db),
        current_user=Depends(get_current_user_safe),
    ) -> dict:
        from core.tenant_context import get_current_tenant_id

        tenant_id = get_safe_attr(current_user, "tenant_id", None) or get_current_tenant_id()
        result = await enforce_limit(db, tenant_id, self.limit_type, self.increment)

        if result.get("warning"):
            response.headers["X-Usage-Warning"] = result["warning"]

        return result


async def enforce_workflow_creation(db: AsyncSession, tenant_id: Optional[str], count: int = 1) -> dict:
    """Every place that creates a workflow definition calls this first.

    A workflow counts against the tenant's plan however it is made (REST,
    template, NL, duplicate, solution install, ...).
    editions/enterprise/tests/unit/test_workflow_creation_is_limited.py fails for any module
    that constructs ``WorkflowDefinition(`` without it.
    """
    return await enforce_limit(db, tenant_id, LimitType.WORKFLOWS, count)


# Pre-built dependencies for common resource types
enforce_workflow_limit = EnforceLimitDep(LimitType.WORKFLOWS)
enforce_agent_limit = EnforceLimitDep(LimitType.AGENTS)
enforce_user_limit = EnforceLimitDep(LimitType.USERS)
enforce_api_call_limit = EnforceLimitDep(LimitType.API_CALLS)
enforce_execution_limit = EnforceLimitDep(LimitType.EXECUTIONS)
enforce_adapter_limit = EnforceLimitDep(LimitType.ADAPTERS)
