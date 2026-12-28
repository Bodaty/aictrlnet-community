"""MCP tool executor — delegates tool calls to existing AICtrlNet services.

Execution pipeline (see docs/architecture/MCP_SERVER_ARCHITECTURE_SPEC.md):

1. Plan gate       — ``plan_gate.enforce_plan`` — raises ``PlanError``
2. Scope check     — new-taxonomy + legacy compatibility expansion
3. Compliance gate — Enterprise-only ``MCPComplianceManager.enforce_compliance``
4. Rate bucket     — Redis per-(principal, tool, window); raises ``RateError``
5. With-metering   — idempotency lookup, atomic quota charge, timeout,
                     handler execution, refund on ``RefundableError``,
                     idempotency store
6. Audit log       — Enterprise-only ``MCPComplianceManager.audit_mcp_operation``
7. Metrics emit    — ``observability.record_invocation``

Each handler receives ``(arguments, db, user_id)`` and returns a plain
dict. The protocol layer wraps the result in MCP content format.
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Set

from sqlalchemy.ext.asyncio import AsyncSession

from core.config import get_settings
from core.mcp_access import MCPCaller, can_read, can_use
from core.tenant_context import DEFAULT_TENANT_ID, TenantContext, get_tenant_id_or_none

from . import observability, self_server
from .metering import (
    QuotaError,
    RefundableError,
    ToolTimeoutError,
    with_metering,
)
from .plan_gate import (
    PLAN_MUTATING_TOOLS,
    PlanError,
    PlanService,
    enforce_plan,
)
from .rate_bucket import RateError, check_rate
from .scopes import scopes_satisfy
from .tools import TOOL_SCOPES
from core import background_tasks

from core.error_refs import failure_message
from core.exceptions import BaseAPIException, InvalidRequest

logger = logging.getLogger(__name__)

# Strong references to background adapter-generation tasks. The event loop holds
# only a weak reference, so an unreferenced task can be garbage-collected
# mid-flight — the generation would silently never finish and the poll tool
# would report a status that never advances.
_BACKGROUND_TASKS: set = set()

# Strong references to detached audit-write tasks (see _audit_if_enterprise).
# A cancellation of the caller shields the write in flight rather than
# cancelling it with the caller; same "event loop only weak-refs a bare
# task" hazard as _BACKGROUND_TASKS above.
_AUDIT_TASKS: set = set()


class ToolExecutionError(Exception):
    pass


def _require(arguments: Dict[str, Any], *fields: str) -> None:
    """Fail loudly when a required tool argument is missing.

    Call this BEFORE the handler's own try/except. Handlers that read required
    arguments with bracket access inside their try block turned the resulting
    KeyError into a successful-looking empty payload (isError: false), which
    hid the failure from callers and from audit_mcp_tool_registry.py alike.

    Reports every missing field at once — reporting only the first means the
    caller fixes one, retries, and discovers the next.
    """
    missing = [f for f in fields if arguments.get(f) in (None, "")]
    if missing:
        raise ToolExecutionError(
            f"missing required argument(s): {', '.join(missing)}"
        )


async def _require_tenant_row(db: AsyncSession, model: Any, row_id: Any, what: str) -> None:
    """Refuse a row of another tenant before a tool reads, runs or changes it by id.

    Row-level security hides other tenants' rows only on a session it scopes; a tool can be handed an
    admin session, so the tenant is checked here, against the one ``execute_tool`` bound for the call
    (a superuser's is the tenant the call names). Another tenant's row answers "not found", like a
    missing one."""
    import uuid

    from sqlalchemy import select

    from core.tenant_context import get_current_tenant_id

    try:
        wants_uuid = model.__table__.c.id.type.python_type is uuid.UUID
    except NotImplementedError:
        wants_uuid = False
    key: Any = row_id
    if wants_uuid:
        try:
            key = uuid.UUID(str(row_id))
        except ValueError:
            raise ToolExecutionError(f"{what} {row_id} not found") from None
    found = (await db.execute(
        select(model.id).where(model.id == key, model.tenant_id == get_current_tenant_id())
    )).scalar_one_or_none()
    if found is None:
        raise ToolExecutionError(f"{what} {row_id} not found")


class ScopeError(Exception):
    pass


class ComplianceError(Exception):
    pass


class AGPBlockedError(Exception):
    """Raised when an outbound MCP tool call is blocked by an AGP policy.

    Carries structured data so the transport layer can surface a
    machine-readable `policy_blocked` payload (mirrors QuotaError.to_payload).
    """

    def __init__(
        self,
        policy_id: str,
        policy_name: str,
        rule_id: str,
        severity: str,
        reason: str,
    ) -> None:
        self.policy_id = policy_id
        self.policy_name = policy_name
        self.rule_id = rule_id
        self.severity = severity
        self.reason = reason
        super().__init__(
            f"Blocked by policy '{policy_name}' rule '{rule_id}': {reason}"
        )

    def to_payload(self) -> dict:
        return {
            "error": "policy_blocked",
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "reason": self.reason,
        }


# Outbound MCP tools whose user-controllable string args must be evaluated
# against active AGP policies before the call runs. Each entry maps the tool
# name to the tuple of argument keys whose string values to scan. Phase 1
# scope: messaging tools only — the immediate Claim 7 governance gap.
MCP_AGP_GATED_TOOLS: Dict[str, tuple] = {
    "send_channel_message": ("message",),
    "send_message":         ("message",),
}


# Re-export pipeline errors for the protocol layer
__all__ = [
    "AGPBlockedError",
    "ComplianceError",
    "PlanError",
    "QuotaError",
    "RateError",
    "ScopeError",
    "ToolExecutionError",
    "ToolTimeoutError",
    "execute_tool",
]


async def execute_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    db: AsyncSession,
    user_id: str,
    api_key: Optional[Any] = None,
    tenant_id: Optional[str] = None,
    plan_service: Optional[PlanService] = None,
    caller: Optional[Any] = None,
    token_scopes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Execute an MCP tool for its caller's tenant.

    The tenant is the caller's (``caller.tenant_id``); a platform superuser may act in the tenant the call
    names (``tenant_id``), as on the REST routes. The tenant context is bound to it for the whole call and
    restored after, so a handler that reads ``get_current_tenant_id()`` reads that tenant whatever bound
    the request, or left a context behind. A call with no tenant, or a member's call naming a tenant other
    than its own, is refused: nothing falls back to the default tenant.
    """
    acts_anywhere = caller is None or bool(getattr(caller, "is_superuser", False))
    tenant = tenant_id if (acts_anywhere and tenant_id) else getattr(caller, "tenant_id", None)
    if not tenant:
        raise ToolExecutionError(f"{tool_name} needs a caller with a tenant")
    if tenant_id and str(tenant_id) != str(tenant):
        raise ToolExecutionError(f"{tool_name} was called for a tenant other than its caller's")
    with TenantContext(str(tenant)):
        return await _execute_tool_for_tenant(
            tool_name, arguments, db, user_id, api_key=api_key, tenant_id=str(tenant),
            plan_service=plan_service, caller=caller, token_scopes=token_scopes)


async def _execute_tool_for_tenant(
    tool_name: str,
    arguments: Dict[str, Any],
    db: AsyncSession,
    user_id: str,
    api_key: Optional[Any] = None,
    tenant_id: Optional[str] = None,
    plan_service: Optional[PlanService] = None,
    caller: Optional[Any] = None,
    token_scopes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Execute an MCP tool through the full pipeline, the tenant context already bound to ``tenant_id``.

    ``caller`` is the authenticated principal, needed by the tools that act on
    MCP server rows. A missing one becomes a plain owner with this ``user_id``,
    which fails closed: a superuser is only ever recognised from a real
    principal, never inferred.
    """

    # One PlanService per HTTP request (passed in from protocol.py).
    # If not supplied, create a per-call one (safe but loses batch caching).
    plan_service = plan_service or PlanService(db)
    start = time.monotonic()
    status = "unknown"
    plan_tier = "unknown"

    try:
        # 1. Plan gate
        try:
            plan_tier = await enforce_plan(tool_name, tenant_id, plan_service)
        except PlanError as e:
            observability.record_plan_denied(
                tool=tool_name,
                current_plan=e.current,
                required_plan=e.required,
                tenant_id=tenant_id,
            )
            status = "plan_denied"
            raise

        # 2. Scope check. JWT users are not scope-limited; tenant isolation is enforced in
        #    each handler and by RLS. A key's or OAuth2 token's scopes can only narrow what
        #    its user may do (``token_scopes`` is the token's grant, from get_current_user).
        #    A tool that declares no scope is closed to keys and tokens.
        granted, auth_type, kind = None, None, None
        if api_key is not None:
            granted, auth_type, kind = getattr(api_key, "scopes", []) or [], "api_key", "API key"
        elif token_scopes is not None:
            granted, auth_type, kind = list(token_scopes), "oauth2", "OAuth2 token"
        if granted is not None:
            required = TOOL_SCOPES.get(tool_name)
            if not required:
                status = "scope_denied"
                raise ScopeError(f"{tool_name} declares no scope, so an {kind} can't call it")
            if not scopes_satisfy(granted, required):
                missing = [s for s in required if not scopes_satisfy(granted, [s])]
                observability.record_scope_denied(
                    tool=tool_name,
                    auth_type=auth_type,
                    missing=missing,
                    tenant_id=tenant_id,
                )
                status = "scope_denied"
                raise ScopeError(
                    f"{kind} missing required scope(s) for {tool_name}: {missing}"
                )

        # 3. Enterprise compliance check
        await _enforce_compliance_if_enterprise(tool_name, tenant_id, db, plan_tier=plan_tier)

        # 4. AGP outbound-content gate (Phase 1: messaging tools only)
        try:
            await _enforce_agp_gate(
                tool_name, arguments, tenant_id, db, plan_tier=plan_tier
            )
        except AGPBlockedError as e:
            observability.record_policy_blocked(
                tool=tool_name,
                policy_id=e.policy_id,
                rule_id=e.rule_id,
                severity=e.severity,
                tenant_id=tenant_id,
            )
            status = "policy_blocked"
            raise

        # 5. Per-tool rate bucket (Redis / in-memory fallback)
        try:
            await check_rate(
                tool_name=tool_name,
                api_key=api_key,
                user_id=user_id,
                tenant_id=tenant_id,  # A10: tenant-scoped principal
            )
        except RateError as e:
            observability.record_rate_denied(
                tool=tool_name,
                window=e.window,
                limit=e.limit,
                tenant_id=tenant_id,
            )
            status = "rate_limited"
            raise

        # 6. With-metering (idempotency + atomic quota + timeout + refund)
        handler = TOOL_HANDLERS.get(tool_name)
        if not handler:
            raise ToolExecutionError(f"Unknown tool: {tool_name}")

        async def run_handler():
            if tool_name in _CALLER_AWARE_TOOLS:
                return await handler(
                    arguments, db, user_id,
                    caller=caller or MCPCaller(user_id=_caller_owner_id(user_id),
                                               tenant_id=tenant_id),
                )
            return await handler(arguments, db, user_id)

        try:
            result = await with_metering(
                tool_name=tool_name,
                args=arguments,
                tenant_id=tenant_id or DEFAULT_TENANT_ID,
                edition=plan_tier,
                db=db,
                handler=run_handler,
            )
        except QuotaError as e:
            observability.record_quota_denied(
                tool=tool_name,
                meter=e.meter,
                limit=e.limit,
                used=e.used,
                tenant_id=tenant_id,
            )
            status = "quota_exceeded"
            raise
        except ToolTimeoutError:
            status = "timeout"
            raise
        except (RefundableError, ToolExecutionError, ScopeError, ComplianceError):
            status = "handler_error"
            raise
        except (BaseAPIException, InvalidRequest) as e:
            # Our own errors (not found, validation, refusals): messages we wrote for the caller.
            status = "handler_error"
            raise ToolExecutionError(str(e)) from e
        except Exception as e:
            status = "handler_error"
            raise ToolExecutionError(failure_message(logger, f"run the {tool_name} tool", e)) from None

        # Bust plan cache if this tool may have changed the plan/subscription
        if tool_name in PLAN_MUTATING_TOOLS:
            plan_service.bust_cache(tenant_id)

        status = "success"
        return result

    finally:
        duration = time.monotonic() - start
        # 7. Metrics — always emit, regardless of outcome
        observability.record_invocation(
            tool=tool_name,
            status=status,
            plan=plan_tier,
            duration_seconds=duration,
            tenant_id=tenant_id,
        )
        # 6. Audit — always attempted; fails secure only on an Enterprise
        #    DEPLOYMENT (AICTRLNET_EDITION=enterprise), regardless of the
        #    caller's own plan tier
        await _audit_if_enterprise(
            tool_name,
            arguments,
            None if status != "success" else {"status": "ok"},
            user_id,
            tenant_id,
            duration * 1000,
            status,
            db,
            plan_tier=plan_tier,
        )


async def _enforce_compliance_if_enterprise(
    tool_name: str,
    tenant_id: Optional[str],
    db: AsyncSession,
    plan_tier: str = "community",
) -> None:
    """Enforce Enterprise compliance gate before tool execution.

    Wave 7 A2: **fail-secure for Enterprise plan tier**. If the
    compliance service is reachable but errors mid-check, previously
    we logged a warning and let the tool through — which is unsafe for
    SOC2/HIPAA-scoped deploys. Now: Enterprise-plan callers fail with
    ComplianceError on unexpected errors; Community/Business keep the
    warning-and-continue behavior (they don't expect compliance
    enforcement).

    Controlled by ``MCP_COMPLIANCE_REQUIRED_FOR_ENTERPRISE`` (default
    ``true``). Operators can flip to ``false`` for an intentional
    graceful-degradation window.
    """
    try:
        from aictrlnet_enterprise.services.mcp_compliance import MCPComplianceManager  # type: ignore
    except ImportError:
        return
    try:
        svc = MCPComplianceManager()
        compliant, reason = await svc.enforce_compliance(
            server_id=self_server.SELF_SERVER_ID,
            tenant_id=tenant_id or DEFAULT_TENANT_ID,
            capability=tool_name,
            db=db,
        )
        if not compliant:
            observability.record_compliance_denied(
                tool=tool_name,
                reason=reason or "compliance denied",
                tenant_id=tenant_id,
            )
            raise ComplianceError(reason or "Compliance check failed")
    except ComplianceError:
        raise
    except Exception as e:
        import os

        fail_secure = (
            plan_tier == "enterprise"
            and os.environ.get("MCP_COMPLIANCE_REQUIRED_FOR_ENTERPRISE", "true").lower() == "true"
        )
        if fail_secure:
            observability.record_compliance_denied(
                tool=tool_name,
                reason=f"compliance service error: {e}",
                tenant_id=tenant_id,
            )
            raise ComplianceError(
                failure_message(logger, "reach the enterprise compliance service", e)
            ) from None
        logger.warning("Compliance check errored for %s: %s", tool_name, e)


async def _enforce_agp_gate(
    tool_name: str,
    arguments: Dict[str, Any],
    tenant_id: Optional[str],
    db: AsyncSession,
    plan_tier: str = "community",
) -> None:
    """Enforce AGP policies on outbound MCP tools (e.g. send_channel_message).

    For each tool in MCP_AGP_GATED_TOOLS, scan its user-controllable string
    args against active AGP policies for the tenant. First hard-block
    violation raises AGPBlockedError; the executor catches it, records
    `policy_blocked` audit + observability, and the transport returns a
    structured tool error to the caller.

    Degradation:
      - Community-only deploys (Business edition not importable) → fail-open;
        AGP isn't part of the product surface there.
      - Business / Enterprise where the AGP service errors mid-evaluation
        → fail-secure (mirrors the compliance-gate pattern). Operators can
        flip to fail-open with MCP_AGP_REQUIRED_FOR_BUSINESS=false during a
        graceful-degradation window.
    """
    content_keys = MCP_AGP_GATED_TOOLS.get(tool_name)
    if not content_keys or not tenant_id:
        return

    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.agp_evaluation import (  # type: ignore
            AGPEvaluationService,
        )
    except ImportError:
        # Community-only deploy; no AGP service shipped → fail-open.
        return

    try:
        svc = AGPEvaluationService(db)
        for key in content_keys:
            content = arguments.get(key)
            if not isinstance(content, str) or not content:
                continue
            result = await svc.evaluate_outbound_content(
                content=content, tenant_id=tenant_id
            )
            if not result.get("compliant", True):
                blocked = result.get("blocked_by")
                raise AGPBlockedError(
                    policy_id=getattr(blocked, "id", "unknown"),
                    policy_name=getattr(blocked, "name", "unknown"),
                    rule_id=result.get("rule_id", ""),
                    severity=result.get("severity", "medium"),
                    reason=result.get("reason", "Policy violation"),
                )
    except AGPBlockedError:
        raise
    except Exception as e:
        import os
        fail_secure = (
            plan_tier in ("business", "enterprise")
            and os.environ.get("MCP_AGP_REQUIRED_FOR_BUSINESS", "true").lower()
            == "true"
        )
        if fail_secure:
            raise AGPBlockedError(
                policy_id="agp_service_unavailable",
                policy_name="agp_service_unavailable",
                rule_id="-",
                severity="high",
                reason=failure_message(logger, "reach the AGP evaluation service", e),
            ) from None
        logger.warning("AGP gate degraded for %s: %s; allowing", tool_name, e)


async def _audit_if_enterprise(
    tool_name: str,
    request_data: dict,
    response_data: Any,
    user_id: str,
    tenant_id: Optional[str],
    duration_ms: float,
    status: str,
    db: AsyncSession,
    plan_tier: str = "community",
) -> None:
    """Persist the MCP tool call to the Enterprise audit log.

    Wave 7 A12 / M3: **fail-secure keyed on the deployment edition**, not
    the caller's tenant plan. Previously this gate matched Enterprise
    plan tier, so a community-plan tenant on an Enterprise deployment
    could silently lose audit rows — audit completeness is an obligation
    of the installation, not the buyer's tier. Now: if the audit service
    errors and this process is running as ``AICTRLNET_EDITION=enterprise``,
    the tool call surfaces as a ComplianceError so the caller knows the
    trail is incomplete, regardless of ``plan_tier``. Non-Enterprise
    deployments log a warning and continue. ``plan_tier`` no longer
    decides ``fail_secure``, but it is logged in this function's
    warning/error lines for diagnostic context (the caller also uses it
    for its own metrics via ``observability.record_invocation``).

    M2: the write itself runs on ``self_server.audit_session()`` — its own
    admin transaction on a dedicated NullPool connection — instead of the
    request's own ``db`` session. By the time this runs (``execute_tool``'s
    ``finally``), the request session can be unusable: a metering timeout
    cancels asyncpg mid-statement, and this function's own ``commit()``
    would otherwise commit/rollback whatever the handler left pending on
    that same session. ``db`` stays in the signature for the caller and is
    deliberately unused here.

    M2 review fix: the write runs as a task, awaited via ``asyncio.shield()``.
    A cancellation of THIS coroutine (client disconnect, worker shutdown, an
    outer ``asyncio.wait_for`` around ``execute_tool`` — the tier-A sweep does
    exactly that) is a ``BaseException`` that would otherwise skip the
    ``except Exception`` below and lose the audit row with zero
    observability. ``shield()`` lets the write keep running detached instead
    of being cancelled with it; its outcome is then only observable via a
    done-callback, since by the time it finishes there is no caller left to
    raise ``ComplianceError`` to.

    Controlled by the same ``MCP_COMPLIANCE_REQUIRED_FOR_ENTERPRISE``
    flag as A2.
    """
    try:
        from aictrlnet_enterprise.services.mcp_compliance import MCPComplianceManager  # type: ignore
    except ImportError:
        return

    import os

    fail_secure = (
        os.environ.get("AICTRLNET_EDITION", "community").strip().lower() == "enterprise"
        and os.environ.get("MCP_COMPLIANCE_REQUIRED_FOR_ENTERPRISE", "true").lower() == "true"
    )

    async def _write() -> None:
        svc = MCPComplianceManager()
        async with self_server.audit_session() as audit_db:
            server_id = await self_server.resolve_self_server_id(audit_db)
            await svc.audit_mcp_operation(
                tenant_id=tenant_id or DEFAULT_TENANT_ID,
                user_id=user_id,
                operation_type=f"mcp_tool:{tool_name}",
                operation_status=status,
                server_id=server_id,
                request_data=request_data,
                response_data=response_data,
                duration_ms=duration_ms,
                db=audit_db,
            )

    task = asyncio.create_task(_write())
    _AUDIT_TASKS.add(task)
    task.add_done_callback(_AUDIT_TASKS.discard)

    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        # Our own await was cancelled, not the shielded task — it keeps
        # running detached. There is no caller left to raise ComplianceError
        # to once we re-raise below, so just count + warn if it eventually
        # fails; a successful detached write logs nothing.
        def _on_detached_done(t: "asyncio.Task") -> None:
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                observability.record_audit_write_failed(
                    tool=tool_name, fail_secure=fail_secure, error=str(exc), tenant_id=tenant_id
                )
                logger.warning(
                    "Enterprise audit logging failed after the caller was "
                    "cancelled (write finished detached, plan_tier=%s): %s",
                    plan_tier, exc,
                )

        task.add_done_callback(_on_detached_done)
        raise
    except Exception as e:
        observability.record_audit_write_failed(
            tool=tool_name, fail_secure=fail_secure, error=str(e), tenant_id=tenant_id
        )
        if fail_secure:
            logger.error(
                "Enterprise audit log failed (plan_tier=%s) — raising: %s",
                plan_tier, e,
            )
            raise ComplianceError(
                failure_message(logger, "write the enterprise audit trail", e)
            ) from None
        logger.warning(
            "Enterprise audit logging failed (plan_tier=%s): %s", plan_tier, e
        )


# ---------------------------------------------------------------------------
# Tool handlers (unchanged from v1 — new-wave handlers will be appended
# as those waves land)
# ---------------------------------------------------------------------------

import json as _json  # noqa: E402


async def _handle_create_workflow(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.nlp import NLPService

    svc = NLPService(db)
    result = await svc.process_natural_language(
        prompt=arguments["description"],
        context={"mode": "create", "user_id": user_id, "workflow_name": arguments.get("name")},
        user_id=user_id,
    )
    if "error" in result and result["error"]:
        raise ToolExecutionError(result["error"])

    workflow = result.get("workflow") or {}
    definition = workflow.get("definition") or {}
    nodes = definition.get("nodes") or []
    return {
        "workflow_id": workflow.get("id"),
        "name": workflow.get("name"),
        "node_count": len(nodes),
        "status": "created",
        "message": f"Created workflow '{workflow.get('name', 'Untitled')}' with {len(nodes)} nodes",
        **({"warnings": result["warnings"]} if result.get("warnings") else {}),
    }


async def _handle_list_workflows(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.workflow_service import WorkflowService

    svc = WorkflowService(db)
    q = arguments.get("q")
    workflows = await svc.list_workflows(
        filters={"name": q} if q else None,
        limit=arguments.get("limit", 20),
        offset=arguments.get("offset", 0),
    )
    return {
        "workflows": [
            {
                "id": str(w.id),
                "name": w.name,
                # WorkflowDefinition has no status column — it tracks active/inactive.
                "status": "active" if getattr(w, "active", False) else "inactive",
                "created_at": str(getattr(w, "created_at", "")),
            }
            for w in workflows
        ],
        "count": len(workflows),
    }


async def _handle_get_workflow(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.workflow_service import WorkflowService

    svc = WorkflowService(db)
    workflow = await svc.get_workflow(arguments["workflow_id"])
    if not workflow:
        raise ToolExecutionError(f"Workflow {arguments['workflow_id']} not found")

    definition = getattr(workflow, "definition", {}) or {}
    nodes = definition.get("nodes", [])
    return {
        "id": str(workflow.id),
        "name": workflow.name,
        "description": getattr(workflow, "description", ""),
        "status": getattr(workflow, "status", "unknown"),
        "node_count": len(nodes),
        "definition": definition,
        "created_at": str(getattr(workflow, "created_at", "")),
    }


async def _handle_execute_workflow(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from models.community_complete import WorkflowDefinition
    from services.workflow_service import WorkflowService

    await _require_tenant_row(db, WorkflowDefinition, arguments["workflow_id"], "Workflow")
    svc = WorkflowService(db)
    # Pass dry_run through. WorkflowService composes with
    # dry_run_interceptor.resolve_dry_run, which OR-merges request /
    # session / agent / pod scopes — a true value at any layer wins.
    dry_run = bool(arguments.get("dry_run", False))
    execute_kwargs = {
        "workflow_id": arguments["workflow_id"],
        "input_data": arguments.get("input_data"),
        "user_id": user_id,
    }
    try:
        import inspect
        if "dry_run" in inspect.signature(svc.execute_workflow).parameters:
            execute_kwargs["dry_run"] = dry_run
    except Exception:
        pass
    execution = await svc.execute_workflow(**execute_kwargs)
    return {
        "execution_id": str(execution.id),
        "status": getattr(execution, "status", "started"),
        "dry_run": dry_run,
        "dry_run_source": getattr(execution, "dry_run_source", "request" if dry_run else None),
        "message": f"Workflow execution started: {execution.id}",
    }


async def _handle_get_execution_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from models.workflow_execution import WorkflowExecution
    from services.workflow_execution import WorkflowExecutionService

    await _require_tenant_row(db, WorkflowExecution, arguments["execution_id"], "Execution")
    svc = WorkflowExecutionService(db)
    details = await svc.get_execution_details(arguments["execution_id"])
    if not details:
        raise ToolExecutionError(f"Execution {arguments['execution_id']} not found")
    return details


async def _handle_list_templates(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.workflow_template_service import create_workflow_template_service
    from schemas.workflow_templates import TemplateListRequest

    svc = create_workflow_template_service()
    request = TemplateListRequest(
        category=arguments.get("category"),
        limit=arguments.get("limit", 20),
        skip=0,
        # MCP response returns only id/name/description/category — skip the
        # per-template definition-file reads that otherwise block the worker.
        load_preview=False,
    )
    templates, total = await svc.list_templates(db=db, user_id=user_id, request=request)
    return {
        "templates": [
            {
                "id": str(t.id),
                "name": t.name,
                "description": getattr(t, "description", ""),
                "category": getattr(t, "category", ""),
            }
            for t in templates
        ],
        "total": total,
    }


async def _handle_assess_quality(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from mcp_server.services.quality import MCPQualityService

    svc = MCPQualityService(db)
    return await svc.assess_quality(
        content=arguments["content"],
        content_type=arguments.get("content_type", "text"),
        criteria=arguments.get("criteria"),
    )


async def _handle_send_message(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """One v5 turn on the caller's active session (spec §7 "Turn paths"): the
    registered edition's turn, under its budgets and confirmation gate. A write
    that needs confirmation comes back as a proposal; "yes" in the next
    send_message runs it."""
    from services.conversation_service_registry import get_conversation_service_class
    from services.conversation_turn_runner import TurnFailed, run_turn

    svc = get_conversation_service_class()(db)
    active_sessions = await svc.get_active_sessions(user_id)
    if active_sessions:
        session = active_sessions[0]
    else:
        session = await svc.create_session(user_id)

    try:
        result = await run_turn(svc, session.id, arguments["message"], user_id, channel_type="mcp")
    except TurnFailed as e:
        raise ToolExecutionError(f"The assistant could not complete this turn: {e}") from e
    return {
        "session_id": str(session.id),
        "message_id": result.get("message_id"),
        "response": result.get("content", ""),
        "tools_executed": result.get("tools_executed", []),
        "all_successful": result.get("all_successful", True),
        "ui_blocks": result.get("ui_blocks", []),
        "created_workflow": result.get("created_workflow"),
        "turn": result.get("turn"),
    }


async def _handle_evaluate_policy(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import sys
    import time as _time

    if "/workspace/editions/business/src" not in sys.path:
        sys.path.insert(0, "/workspace/editions/business/src")
    if "/workspace/editions/community/src" not in sys.path:
        sys.path.insert(0, "/workspace/editions/community/src")

    try:
        from aictrlnet_business.services.agp_evaluation import AGPEvaluationService
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc
    from core.tenant_context import get_current_tenant_id

    svc = AGPEvaluationService(db)
    tenant_id = get_current_tenant_id()
    policy = await svc.get_policy(arguments["policy_id"], tenant_id=tenant_id)
    if not policy:
        raise ToolExecutionError(f"Policy {arguments['policy_id']} not found")

    content = arguments["content"]
    rules_raw = _json.loads(policy.rules) if isinstance(policy.rules, str) else (policy.rules or [])
    rules = rules_raw if isinstance(rules_raw, list) else [rules_raw] if rules_raw else []

    start = _time.time()
    violations = AGPEvaluationService.evaluate_rules_against_content(
        policy.rules, content
    )
    elapsed = (_time.time() - start) * 1000
    return {
        "passed": len(violations) == 0,
        "policy_id": arguments["policy_id"],
        "policy_name": policy.name,
        "violations": violations,
        "matched_rules": len(violations),
        "total_rules": len(rules),
        "execution_time_ms": round(elapsed, 2),
    }


async def _handle_list_policies(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import sys

    if "/workspace/editions/business/src" not in sys.path:
        sys.path.insert(0, "/workspace/editions/business/src")
    if "/workspace/editions/community/src" not in sys.path:
        sys.path.insert(0, "/workspace/editions/community/src")

    try:
        from aictrlnet_business.services.agp_evaluation import AGPEvaluationService
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc
    from core.tenant_context import get_current_tenant_id

    svc = AGPEvaluationService(db)
    tenant_id = get_current_tenant_id()
    policies = await svc.get_policies(tenant_id=tenant_id)
    return {
        "policies": [
            {
                "id": str(p.id),
                "name": p.name,
                "description": getattr(p, "description", ""),
                "policy_type": getattr(p, "policy_type", ""),
                "enabled": getattr(p, "enabled", True),
            }
            for p in (policies[: arguments.get("limit", 20)])
        ],
        "count": len(policies),
    }


async def _handle_check_compliance(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import sys

    if "/workspace/editions/enterprise/src" not in sys.path:
        sys.path.insert(0, "/workspace/editions/enterprise/src")
    if "/workspace/editions/business/src" not in sys.path:
        sys.path.insert(0, "/workspace/editions/business/src")
    if "/workspace/editions/community/src" not in sys.path:
        sys.path.insert(0, "/workspace/editions/community/src")

    try:
        from aictrlnet_enterprise.services.mcp_compliance import MCPComplianceManager
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Enterprise edition or higher"
        ) from exc
    from core.tenant_context import get_current_tenant_id

    svc = MCPComplianceManager()
    tenant_id = get_current_tenant_id()
    return await svc.check_server_compliance(
        server_id=arguments["server_id"],
        tenant_id=tenant_id,
        db=db,
    )


# ---------------------------------------------------------------------------
# Wave 1 handlers — Three-Layer Reach + Control Spectrum + Approvals
# ---------------------------------------------------------------------------


async def _handle_list_adapters(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """List native adapters + surface the total reach (native + platform
    integrations + self-extending). The 'total' count here is native
    adapter definitions; the 'reach_summary' is what the v9/v11
    '10,000+ tools' claim actually refers to — each platform-integration
    gateway (n8n, Zapier, Make, Power Automate) fronts thousands of
    user-defined workflows that run through AICtrlNet's governance, plus
    self_extend can synthesize new adapters on demand."""
    import os
    from services.adapter import AdapterService

    # Use the edition the server is actually running as (env var set by
    # docker-compose per service) so Enterprise sees all 48 adapters, not
    # just Community's 23.
    edition = os.environ.get("AICTRLNET_EDITION", "community").lower()

    svc = AdapterService(db)
    adapters, total = await svc.discover_adapters(
        edition=edition,
        category=arguments.get("category"),
        search=arguments.get("search"),
        skip=arguments.get("offset", 0),
        limit=arguments.get("limit", 50),
        include_unavailable=bool(arguments.get("include_unavailable", False)),
    )

    # Reach context — makes the "10,000+ tools" marketing claim
    # defensible when Claude inspects this tool output.
    PLATFORM_GATEWAYS = [
        {"name": "n8n", "tool": "execute_n8n_workflow", "reach": "~10k+ community workflows"},
        {"name": "Zapier", "tool": "execute_zapier_zap", "reach": "~7k+ app integrations"},
        {"name": "Make", "tool": "execute_make_scenario", "reach": "~2k+ app modules"},
        {"name": "Power Automate", "tool": "execute_power_automate_flow", "reach": "~1k+ connectors"},
    ]
    reach_summary = {
        "native_adapters": total,
        "platform_gateways": PLATFORM_GATEWAYS,
        "self_extending": {
            "tool": "self_extend",
            "description": "Claude can research any API and generate a governed adapter on demand",
        },
        "note": (
            "Native adapters are AICtrlNet's first-party integrations. Platform "
            "gateways front existing automation ecosystems (n8n/Zapier/Make/Power "
            "Automate) — each exposes thousands of user-defined workflows through "
            "AICtrlNet's governance pipeline. self_extend synthesizes new adapters "
            "at runtime. Summed reach is the v11 '10,000+ tools' claim."
        ),
    }

    return {
        "adapters": [
            {
                "id": str(getattr(a, "id", "")),
                "name": getattr(a, "name", None),
                "category": getattr(a, "category", None),
                "edition": getattr(a, "min_edition", None),
                "description": getattr(a, "description", None),
                "available": getattr(a, "available", True),
            }
            for a in adapters
        ],
        "total": total,
        "reach_summary": reach_summary,
    }


async def _handle_get_adapter(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.adapter import AdapterService

    svc = AdapterService(db)
    adapter = await svc.get_adapter(arguments["adapter_id"], edition="community")
    if not adapter:
        raise ToolExecutionError(f"Adapter {arguments['adapter_id']} not found")
    return {
        "id": str(getattr(adapter, "id", "")),
        "name": getattr(adapter, "name", None),
        "category": getattr(adapter, "category", None),
        "edition": getattr(adapter, "edition", None),
        "description": getattr(adapter, "description", None),
        "capabilities": getattr(adapter, "capabilities", None),
        "auth_type": getattr(adapter, "auth_type", None),
        "available": getattr(adapter, "available", True),
    }


async def _handle_list_my_adapter_configs(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.adapter_config import AdapterConfigService

    svc = AdapterConfigService(db)
    configs, total = await svc.list_user_configs(
        user_id=user_id,
        adapter_type=arguments.get("adapter_type"),
        enabled_only=bool(arguments.get("enabled_only", False)),
        skip=arguments.get("offset", 0),
        limit=arguments.get("limit", 50),
    )
    return {
        "configs": [
            {
                "id": str(c.id),
                "adapter_type": getattr(c, "adapter_type", None),
                "name": getattr(c, "name", None),
                "enabled": getattr(c, "enabled", True),
                "created_at": str(getattr(c, "created_at", "")),
            }
            for c in configs
        ],
        "total": total,
    }


async def _handle_test_adapter_config(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.adapter_config import AdapterConfigService

    from core.platform_shared_rows import SYSTEM_TENANT

    svc = AdapterConfigService(db)
    config = await svc.get_config(config_id=arguments["config_id"], user_id=user_id)
    if not config:
        raise ToolExecutionError(f"Config {arguments['config_id']} not found")
    if config.tenant_id == SYSTEM_TENANT:
        # Testing records its result on the row; a platform key is written on an admin session only.
        raise ToolExecutionError("A platform key is tested with POST /api/v1/adapter-config/config/{id}/test")
    result = await svc.test_config(config, timeout=arguments.get("timeout_seconds", 10))
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "dict"):
        return result.dict()
    return {"result": str(result)}


async def _handle_nl_to_workflow(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.nlp import NLPService

    svc = NLPService(db)
    result = await svc.process_natural_language(
        prompt=arguments["text"],
        context={"mode": "create", "user_id": user_id, **(arguments.get("context") or {})},
        user_id=user_id,
    )
    if "error" in result and result["error"]:
        raise ToolExecutionError(result["error"])

    workflow = result.get("workflow") or {}
    definition = workflow.get("definition") or {}
    nodes = definition.get("nodes") or []
    return {
        "workflow_id": workflow.get("id"),
        "name": workflow.get("name"),
        "node_count": len(nodes),
        "nodes": [
            {"id": n.get("id"), "type": n.get("type"), "label": n.get("label")}
            for n in nodes
        ],
        "status": "created",
        **({"warnings": result["warnings"]} if result.get("warnings") else {}),
    }


async def _handle_analyze_intent(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.nlp import NLPService

    svc = NLPService(db)
    text = arguments["text"]
    intent = await svc._analyze_intent(text)  # noqa: SLF001
    confidence = 0.0
    if isinstance(intent, dict):
        confidence = float(intent.get("confidence", 0.0))
    elif hasattr(intent, "confidence"):
        confidence = float(intent.confidence)
    return {"text": text, "intent": intent, "confidence": confidence}


async def _handle_get_workflow_autonomy(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import select

    from core.tenant_context import get_current_tenant_id
    from models.community_complete import WorkflowDefinition
    from services.autonomy_resolver import CommunityAutonomyResolver
    from services.autonomy_taxonomy import (
        level_to_auto_approve_threshold,
        level_to_phase,
        phase_descriptor,
    )

    workflow_id = arguments["workflow_id"]
    tenant_id = get_current_tenant_id()

    row = (
        await db.execute(
            select(
                WorkflowDefinition.autonomy_level,
                WorkflowDefinition.autonomy_locked,
                WorkflowDefinition.tenant_id,
            ).where(WorkflowDefinition.id == workflow_id, WorkflowDefinition.tenant_id == tenant_id)
        )
    ).one_or_none()
    if row is None:
        raise ToolExecutionError(f"Workflow {workflow_id} not found")
    level, locked, wf_tenant = row

    resolver = CommunityAutonomyResolver(db)
    resolved = await resolver.resolve(
        tenant_id=tenant_id,  # execute_tool binds the caller's tenant
        user_id=user_id,
        workflow_id=workflow_id,
    )
    descriptor = phase_descriptor(resolved.phase)
    eff_level = resolved.level if resolved.level is not None else level
    return {
        "workflow_id": workflow_id,
        "autonomy_level": level,
        "autonomy_locked": bool(locked or False),
        "effective_level": eff_level,
        "phase": resolved.phase or (level_to_phase(level) if level is not None else None),
        "phase_label": descriptor.label,
        "phase_description": descriptor.tagline,
        "auto_approve_threshold": resolved.auto_approve_threshold
        or (level_to_auto_approve_threshold(level) if level is not None else None),
        "source": resolved.source,
    }


async def _handle_preview_autonomy(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import json as _json
    from sqlalchemy import select

    from core.tenant_context import get_current_tenant_id
    from models.community_complete import WorkflowDefinition
    from services.autonomy_taxonomy import (
        level_to_auto_approve_threshold,
        level_to_phase,
        node_risk as static_node_risk,
    )

    workflow_id = arguments["workflow_id"]
    level = int(arguments["level"])
    if not 0 <= level <= 100:
        raise ToolExecutionError("level must be between 0 and 100")

    definition = (
        await db.execute(
            select(WorkflowDefinition.definition).where(
                WorkflowDefinition.id == workflow_id,
                WorkflowDefinition.tenant_id == get_current_tenant_id(),
            )
        )
    ).scalar_one_or_none()
    if definition is None:
        raise ToolExecutionError(f"Workflow {workflow_id} not found")
    if isinstance(definition, str):
        try:
            definition = _json.loads(definition)
        except _json.JSONDecodeError:
            definition = {}

    threshold = level_to_auto_approve_threshold(level)
    nodes = []
    would_gate = 0
    auto_approve = 0
    for node in definition.get("nodes", []) if isinstance(definition, dict) else []:
        node_type = str(node.get("type", ""))
        params = node.get("parameters") or {}
        override = params.get("risk_override") if isinstance(params, dict) else None
        risk = static_node_risk(node_type, risk_override=override)
        gated = risk > threshold
        if gated:
            would_gate += 1
        else:
            auto_approve += 1
        nodes.append(
            {
                "node_id": str(node.get("id", "")),
                "node_type": node_type,
                "risk": risk,
                "would_gate": gated,
            }
        )
    return {
        "workflow_id": workflow_id,
        "level": level,
        "phase": level_to_phase(level),
        "auto_approve_threshold": threshold,
        "total_nodes": len(nodes),
        "would_gate_count": would_gate,
        "auto_approve_count": auto_approve,
        "nodes": nodes,
    }


async def _handle_set_workflow_autonomy(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    from sqlalchemy import select, update

    from core.tenant_context import get_current_tenant_id
    from models.community_complete import WorkflowDefinition

    # Only the tenant's administrator moves or unlocks a workflow's dial; a
    # missing principal is a plain owner (fail closed).
    if not _principal(caller, user_id).is_superuser:
        raise ToolExecutionError("Only an administrator can change a workflow's autonomy")

    workflow_id = arguments["workflow_id"]
    caller_tenant = get_current_tenant_id()

    existing = (
        await db.execute(
            select(WorkflowDefinition.tenant_id, WorkflowDefinition.autonomy_level,
                   WorkflowDefinition.autonomy_locked)
            .where(WorkflowDefinition.id == workflow_id).with_for_update()
        )
    ).one_or_none()
    if existing is None:
        raise ToolExecutionError(f"Workflow {workflow_id} not found")
    wf_tenant, previous_level, previous_locked = existing
    if str(wf_tenant) != str(caller_tenant):
        raise ToolExecutionError("Cross-tenant workflow update denied")

    values: Dict[str, Any] = {}
    if "autonomy_level" in arguments:
        lvl = int(arguments["autonomy_level"])
        if not 0 <= lvl <= 100:
            raise ToolExecutionError("autonomy_level must be 0-100")
        values["autonomy_level"] = lvl
    if "autonomy_locked" in arguments:
        values["autonomy_locked"] = bool(arguments["autonomy_locked"])
    if not values:
        raise ToolExecutionError("No autonomy fields to update")

    await db.execute(
        update(WorkflowDefinition)
        .where(WorkflowDefinition.id == workflow_id)
        .values(**values)
    )
    from core.autonomy_audit import audit_autonomy_change

    before = {"autonomy_level": previous_level, "autonomy_locked": bool(previous_locked)}
    audit_autonomy_change(
        db, scope="workflow", target_id=workflow_id, tenant_id=str(wf_tenant),
        actor_id=_principal(caller, user_id).user_id, before=before, after={**before, **values}, via="mcp")
    await db.commit()
    return await _handle_get_workflow_autonomy(arguments, db, user_id)


def _ensure_business_sys_path() -> None:
    import sys

    if "/workspace/editions/business/src" not in sys.path:
        sys.path.insert(0, "/workspace/editions/business/src")
    if "/workspace/editions/community/src" not in sys.path:
        sys.path.insert(0, "/workspace/editions/community/src")


def _load_industry_pack_loader():
    """Load the Business `industry_pack_loader` module by absolute path.

    Works around the community/business `services/` namespace collision —
    `from services.industry_pack_loader import ...` resolves against the
    first-loaded `services` package (usually Community's), which doesn't
    have this file. `nlp_service.py` uses the same importlib trick.
    """
    import sys
    import importlib.util

    cached = sys.modules.get("industry_pack_loader")
    if cached is not None:
        return cached
    path = "/workspace/editions/business/src/services/industry_pack_loader.py"
    spec = importlib.util.spec_from_file_location("industry_pack_loader", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["industry_pack_loader"] = mod
    spec.loader.exec_module(mod)
    return mod


async def _handle_research_api(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.api_research_service import APIResearchService
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    svc = APIResearchService(llm_service=_research_model())
    spec = await svc.research_api(
        api_name=arguments["api_name"],
        documentation_url=arguments.get("documentation_url"),
        user_context=arguments.get("user_context"),
        tenant_id=get_tenant_id_or_none(),
    )
    return spec


def _research_model():
    """The model API research asks; without one it only knows its built-in list of APIs."""
    from llm.service import LLMService

    return LLMService()


async def _handle_generate_adapter(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    import asyncio as _asyncio

    try:
        from aictrlnet_business.services.generated_adapter_service import (
            GeneratedAdapterService,
        )
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    svc = GeneratedAdapterService(db)
    try:
        record = await svc.create_generated_adapter(
            name=arguments["name"],
            user_id=user_id,
            description=arguments.get("description"),
            generation_mode=arguments.get("generation_mode", "declarative_http"),
            api_name=arguments["api_name"],
        )
    except InvalidRequest as e:
        raise ToolExecutionError(str(e)) from e
    adapter_id = record["id"]

    # The generation runs after this request returns: bind its session to this
    # request's tenant, or it reads and writes as default-tenant under RLS.
    from core.tenant_context import get_current_tenant_id as _current_tenant

    generation_tenant = _current_tenant()

    async def _run_generation():
        try:
            from core.database import bind_session_tenant, get_session_maker

            async with get_session_maker()() as bg_db:
                bind_session_tenant(bg_db, generation_tenant)
                bg_svc = GeneratedAdapterService(bg_db)
                await bg_svc.generate_adapter(
                    adapter_id=adapter_id,
                    api_name=arguments["api_name"],
                    base_url=arguments["base_url"],
                    auth_type=arguments["auth_type"],
                    capabilities=arguments["capabilities"],
                    auth_config=arguments.get("auth_config"),
                )
        except Exception as e:
            logger.exception("Background generate_adapter failed: %s", e)

    _gen_task = background_tasks.spawn(_run_generation())
    _BACKGROUND_TASKS.add(_gen_task)
    _gen_task.add_done_callback(_BACKGROUND_TASKS.discard)

    return {
        "adapter_id": adapter_id,
        "name": record.get("name"),
        "status": record.get("status"),
        "poll_tool": "get_generated_adapter_status",
        "message": (
            "Generation kicked off in the background. Poll "
            "get_generated_adapter_status until status is approved | "
            "awaiting_approval | failed."
        ),
    }


async def _handle_self_extend(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    import asyncio as _asyncio

    try:
        from aictrlnet_business.services.api_research_service import APIResearchService
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc
    try:
        from aictrlnet_business.services.generated_adapter_service import (
            GeneratedAdapterService,
        )
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    research_svc = APIResearchService(llm_service=_research_model())
    spec = await research_svc.research_api(
        api_name=arguments["api_name"],
        documentation_url=arguments.get("documentation_url"),
        user_context=arguments.get("user_context"),
        tenant_id=get_tenant_id_or_none(),
    )

    adapter_svc = GeneratedAdapterService(db)
    try:
        record = await adapter_svc.create_generated_adapter(
            name=arguments["api_name"],
            user_id=user_id,
            description=f"Self-extended from research on '{arguments['api_name']}'",
            generation_mode=arguments.get("generation_mode", "declarative_http"),
            api_name=arguments["api_name"],
            api_documentation_url=arguments.get("documentation_url"),
        )
    except InvalidRequest as e:
        raise ToolExecutionError(str(e)) from e
    adapter_id = record["id"]

    # The generation runs after this request returns: bind its session to this
    # request's tenant, or it reads and writes as default-tenant under RLS.
    from core.tenant_context import get_current_tenant_id as _current_tenant

    generation_tenant = _current_tenant()

    async def _run_generation():
        try:
            from core.database import bind_session_tenant, get_session_maker

            async with get_session_maker()() as bg_db:
                bind_session_tenant(bg_db, generation_tenant)
                bg_svc = GeneratedAdapterService(bg_db)
                await bg_svc.generate_adapter(
                    adapter_id=adapter_id,
                    api_name=spec.get("api_name") or arguments["api_name"],
                    base_url=spec.get("base_url") or "",
                    auth_type=spec.get("auth_type") or "none",
                    capabilities=spec.get("capabilities") or [],
                    auth_config=spec.get("auth_config"),
                    research_data=spec,
                )
        except Exception as e:
            logger.exception("Background self_extend generation failed: %s", e)

    _gen_task = background_tasks.spawn(_run_generation())
    _BACKGROUND_TASKS.add(_gen_task)
    _gen_task.add_done_callback(_BACKGROUND_TASKS.discard)

    return {
        "adapter_id": adapter_id,
        "api_name": spec.get("api_name") or arguments["api_name"],
        "research": {
            "base_url": spec.get("base_url"),
            "auth_type": spec.get("auth_type"),
            "capabilities_count": len(spec.get("capabilities") or []),
            "confidence": spec.get("confidence"),
            "source": spec.get("source"),
        },
        "status": record.get("status"),
        "poll_tool": "get_generated_adapter_status",
    }


async def _handle_list_generated_adapters(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.generated_adapter_service import (
            GeneratedAdapterService,
        )
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    svc = GeneratedAdapterService(db)
    records = await svc.list_generated_adapters(
        user_id=user_id if arguments.get("mine_only") else None,
        status=arguments.get("status"),
        limit=arguments.get("limit", 50),
        offset=arguments.get("offset", 0),
    )
    return {"adapters": records, "count": len(records)}


async def _handle_get_generated_adapter_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.generated_adapter_service import (
            GeneratedAdapterService,
        )
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    svc = GeneratedAdapterService(db)
    record = await svc.get_by_id(arguments["adapter_id"], include_code=False)
    if not record:
        raise ToolExecutionError(f"Adapter {arguments['adapter_id']} not found")
    return {
        "id": record.get("id"),
        "name": record.get("name"),
        "status": record.get("status"),
        "status_message": record.get("status_message"),
        "risk_score": record.get("risk_score"),
        "risk_level": record.get("risk_level"),
        "risk_details": record.get("risk_details"),
        "validation_passed": record.get("validation_passed"),
        "validation_errors": record.get("validation_errors"),
        "generation_mode": record.get("generation_mode"),
        "capabilities": record.get("capabilities"),
        "created_at": record.get("created_at"),
    }


async def _handle_get_generated_adapter_source(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.generated_adapter_service import (
            GeneratedAdapterService,
        )
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    svc = GeneratedAdapterService(db)
    record = await svc.get_by_id(arguments["adapter_id"], include_code=True)
    if not record:
        raise ToolExecutionError(f"Adapter {arguments['adapter_id']} not found")
    return {
        "id": record.get("id"),
        "status": record.get("status"),
        "generation_mode": record.get("generation_mode"),
        "generated_code": record.get("generated_code"),
        "adapter_class_name": record.get("adapter_class_name"),
        "declarative_spec": record.get("declarative_spec"),
        "ast_analysis": record.get("ast_analysis"),
    }


async def _handle_approve_adapter(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.generated_adapter_service import (
            GeneratedAdapterService,
        )
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    svc = GeneratedAdapterService(db)
    try:
        result = await svc.approve_adapter(arguments["adapter_id"], approved_by=user_id)
    except InvalidRequest as e:
        raise ToolExecutionError(str(e)) from e
    if not result:
        raise ToolExecutionError(f"Adapter {arguments['adapter_id']} not found")
    return {
        "id": result.get("id"),
        "status": result.get("status"),
        "message": result.get("status_message"),
    }


async def _handle_reject_adapter(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.generated_adapter_service import (
            GeneratedAdapterService,
        )
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    svc = GeneratedAdapterService(db)
    result = await svc.reject_adapter(
        arguments["adapter_id"],
        rejected_by=user_id,
        reason=arguments.get("reason"),
    )
    if not result:
        raise ToolExecutionError(f"Adapter {arguments['adapter_id']} not found")
    return {
        "id": result.get("id"),
        "status": result.get("status"),
        "message": result.get("status_message"),
    }


async def _handle_activate_adapter(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.generated_adapter_service import (
            GeneratedAdapterService,
        )
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    svc = GeneratedAdapterService(db)
    try:
        result = await svc.activate_adapter(arguments["adapter_id"])
    except InvalidRequest as e:
        raise ToolExecutionError(str(e)) from e
    except ValueError as e:
        raise ToolExecutionError(failure_message(logger, "activate the adapter", e)) from None
    return {
        "id": result.get("id"),
        "status": result.get("status"),
        "registered_adapter_type": result.get("registered_adapter_type"),
        "message": result.get("status_message"),
    }


BROWSER_SERVICE_URL = "http://browser-service:8005/browser/execute"


async def _handle_browser_execute(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import os

    import httpx

    from .browser_safety import BrowserSafetyError, validate_actions

    try:
        actions = validate_actions(
            arguments.get("actions") or [],
            tenant_id=None,
            feature_flags=None,
        )
    except BrowserSafetyError as e:
        raise ToolExecutionError(
            "browser_execute denied: " + failure_message(logger, "pass the browser safety check", e,
                                                         logging.WARNING)) from None

    payload = {
        "actions": actions,
        "timeout_ms": int(arguments.get("timeout_ms", 30_000)),
    }
    if "viewport" in arguments and isinstance(arguments["viewport"], dict):
        payload["viewport"] = arguments["viewport"]

    url = os.environ.get("BROWSER_SERVICE_URL", BROWSER_SERVICE_URL)
    try:
        async with httpx.AsyncClient(timeout=payload["timeout_ms"] / 1000 + 5) as client:
            resp = await client.post(url, json=payload)
    except httpx.HTTPError as e:
        raise ToolExecutionError(failure_message(logger, "reach the browser service", e)) from None

    if resp.status_code != 200:
        raise ToolExecutionError(
            f"browser-service error: {resp.status_code} — {resp.text[:200]}"
        )
    data = resp.json()
    return {
        "success": data.get("success"),
        "total_duration_ms": data.get("total_duration_ms"),
        "page_url": data.get("page_url"),
        "page_title": data.get("page_title"),
        "results": data.get("results", []),
    }


def _import_approval_service():
    """Resolve ApprovalService + typed exceptions in one place.

    The community MCP layer doesn't ship the Business edition, so the import
    is lazy and guarded. Returning the exception classes from the same call
    keeps the handlers below from re-importing them per call.
    """
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.approval import ApprovalService
        from aictrlnet_business.services.approval_exceptions import (
            RequestNotFound,
            ApprovalStateError,
            IdentityError,
            Forbidden,
            TenantMismatchError,
        )
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc
    return (
        ApprovalService,
        (RequestNotFound, ApprovalStateError, IdentityError, Forbidden, TenantMismatchError),
    )


def _agent_tenant_id() -> str:
    """Resolve the calling agent's tenant from the request-scoped contextvar.

    Per APPROVALS_SPEC §6.1, every approval MCP handler must explicitly assert
    tenant scope. The community MCP runtime sets the tenant contextvar from
    JWT/API-key auth before dispatching the tool, so reading it here gives
    us the authoritative tenant id without trusting handler kwargs.
    """
    from core.tenant_context import get_current_tenant_id

    return get_current_tenant_id()


async def _handle_list_pending_approvals(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    ApprovalService, _approval_exc = _import_approval_service()
    tenant_id = _agent_tenant_id()

    svc = ApprovalService(db)
    requests = await svc.list_requests(
        skip=arguments.get("offset", 0),
        limit=arguments.get("limit", 50),
        status="pending",
        workflow_id=arguments.get("workflow_id"),
        user_id=user_id if arguments.get("mine_only") else None,
        tenant_id=tenant_id,
        resource_type=arguments.get("resource_type"),
    )
    return {
        "requests": [
            {
                "id": str(r.id),
                "workflow_id": str(r.workflow_id),
                "requester_id": r.requester_id,
                "status": str(r.status),
                "resource_type": getattr(r, "resource_type", None),
                "resource_id": getattr(r, "resource_id", None),
                "context": getattr(r, "context", None),
                "reason": getattr(r, "reason", None),
                "created_at": str(getattr(r, "created_at", "")),
            }
            for r in requests
        ],
        "count": len(requests),
    }


async def _handle_get_approval(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    ApprovalService, _approval_exc = _import_approval_service()
    tenant_id = _agent_tenant_id()

    svc = ApprovalService(db)
    # Tenant-scoped lookup. A cross-tenant id surfaces as None (not as the
    # other tenant's row), which we then 404 — same shape as REST.
    req = await svc.get_request(arguments["request_id"], tenant_id=tenant_id)
    if not req:
        raise ToolExecutionError(
            f"Approval request {arguments['request_id']} not found"
        )
    return {
        "id": str(req.id),
        "workflow_id": str(req.workflow_id),
        "requester_id": req.requester_id,
        "status": str(req.status),
        "resource_type": getattr(req, "resource_type", None),
        "resource_id": getattr(req, "resource_id", None),
        "context": getattr(req, "context", None),
        "reason": getattr(req, "reason", None),
        "meta_data": getattr(req, "meta_data", None),
        "created_at": str(getattr(req, "created_at", "")),
    }


async def _handle_approve_request(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    ApprovalService, approval_exc = _import_approval_service()
    tenant_id = _agent_tenant_id()

    svc = ApprovalService(db)
    try:
        result = await svc.approve_request(
            request_id=arguments["request_id"],
            approver_id=user_id,
            comments=arguments.get("comments"),
            tenant_id=tenant_id,
        )
    except approval_exc as e:
        # Maps RequestNotFound / ApprovalStateError / IdentityError / Forbidden /
        # TenantMismatchError to a single ToolExecutionError surface; the
        # message preserves the typed-exception class so MCP clients can
        # distinguish 404/409/403 cases by inspecting the wrapped error.
        raise ToolExecutionError(f"{type(e).__name__}: {e}") from e
    except InvalidRequest as e:
        raise ToolExecutionError(str(e)) from e
    except ValueError as e:
        raise ToolExecutionError(failure_message(logger, "approve the request", e)) from None
    return result


async def _handle_reject_request(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    ApprovalService, approval_exc = _import_approval_service()
    tenant_id = _agent_tenant_id()

    svc = ApprovalService(db)
    try:
        result = await svc.reject_request(
            request_id=arguments["request_id"],
            approver_id=user_id,
            reason=arguments["reason"],
            tenant_id=tenant_id,
        )
    except approval_exc as e:
        raise ToolExecutionError(f"{type(e).__name__}: {e}") from e
    except InvalidRequest as e:
        raise ToolExecutionError(str(e)) from e
    except ValueError as e:
        raise ToolExecutionError(failure_message(logger, "reject the request", e)) from None
    return result


# ---------------------------------------------------------------------------
# Wave 2 handlers — API-key economy + governance visibility
# ---------------------------------------------------------------------------


async def _handle_list_api_keys(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.api_key_service import APIKeyService

    svc = APIKeyService(db)
    response = await svc.list_user_api_keys(user_id=user_id)
    keys = getattr(response, "keys", response)

    def _dump(k):
        if hasattr(k, "model_dump"):
            return k.model_dump(mode="json")
        if hasattr(k, "dict"):
            return k.dict()
        return k

    return {
        "api_keys": [_dump(k) for k in keys],
        "count": getattr(response, "total", len(keys) if hasattr(keys, "__len__") else 0),
    }


async def _handle_get_api_key_usage(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Aggregate APIKeyLog rows for per-tool usage over a window.

    The MCP audit log entry we emit on every tool call (via
    MCPComplianceManager.audit_mcp_operation) keys by
    operation_type=f"mcp_tool:{tool_name}", which is where the per-tool
    grain lives for Enterprise. Community falls back to the api_key_logs
    table's endpoint column as a proxy for tool name.
    """
    from datetime import datetime, timedelta

    from sqlalchemy import func, select

    from models.api_key import APIKey, APIKeyLog

    days = int(arguments.get("days", 30))
    days = max(1, min(days, 90))
    since = datetime.utcnow() - timedelta(days=days)

    # Scope to the caller's keys only (or a specific one they own)
    keys_q = select(APIKey).where(APIKey.user_id == user_id)
    if arguments.get("api_key_id"):
        keys_q = keys_q.where(APIKey.id == arguments["api_key_id"])
    key_rows = (await db.execute(keys_q)).scalars().all()
    key_ids = [str(k.id) for k in key_rows]

    if not key_ids:
        return {"usage": [], "days": days, "total_calls": 0}

    stmt = (
        select(APIKeyLog.endpoint, func.count().label("n"))
        .where(APIKeyLog.api_key_id.in_(key_ids))
        .where(APIKeyLog.created_at >= since)
        .group_by(APIKeyLog.endpoint)
        .order_by(func.count().desc())
    )
    rows = (await db.execute(stmt)).all()
    total = sum(r.n for r in rows)
    return {
        "usage": [{"endpoint": r.endpoint, "calls": int(r.n)} for r in rows],
        "days": days,
        "total_calls": int(total),
        "api_key_ids_included": key_ids,
    }


async def _handle_get_subscription(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.subscription import SubscriptionService
    except ImportError:
        # Community deploys get a minimal synthetic response.
        return {
            "plan": "community",
            "status": "active",
            "edition": "community",
            "features": {},
            "limits": {},
            "available": False,
            "message": "Subscription service not available in this edition",
        }

    svc = SubscriptionService(db)
    sub = await svc.get_current_subscription(user_id=user_id)
    if not sub:
        return {
            "plan": None,
            "status": "none",
            "edition": "community",
            "message": "No active subscription; defaulting to community tier",
        }
    if hasattr(sub, "model_dump"):
        return sub.model_dump()
    if hasattr(sub, "dict"):
        return sub.dict()
    return {"subscription": str(sub)}


async def _handle_get_upgrade_options(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.subscription import SubscriptionService
    except ImportError:
        return {"plans": [], "available": False}

    svc = SubscriptionService(db)
    plans = await svc.get_subscription_plans(
        edition=arguments.get("target_edition")
    )
    out = []
    for p in plans:
        if hasattr(p, "model_dump"):
            out.append(p.model_dump())
        elif hasattr(p, "dict"):
            out.append(p.dict())
        else:
            out.append({"plan": str(p)})
    return {"plans": out, "count": len(out)}


# -- Governance visibility (Business) --


async def _handle_list_ai_policies(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    from sqlalchemy import select

    try:
        from aictrlnet_business.models.ai_governance_complete import AIPolicy
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc
    from core.tenant_context import get_current_tenant_id

    tenant_id = get_current_tenant_id() or "default-tenant"
    query = select(AIPolicy).where(AIPolicy.tenant_id == tenant_id)
    if arguments.get("policy_type"):
        query = query.where(AIPolicy.policy_type == arguments["policy_type"])
    if "enabled" in arguments:
        query = query.where(AIPolicy.enabled == bool(arguments["enabled"]))
    query = query.order_by(AIPolicy.created_at.desc())
    policies = (await db.execute(query)).scalars().all()
    return {
        "policies": [
            {
                "id": str(p.id),
                "name": p.name,
                "description": getattr(p, "description", None),
                "policy_type": getattr(p, "policy_type", None),
                "severity": getattr(p, "severity", None),
                "enabled": getattr(p, "enabled", True),
                "applies_to": getattr(p, "applies_to", None),
                "created_at": str(getattr(p, "created_at", "")),
            }
            for p in policies
        ],
        "count": len(policies),
    }


async def _handle_create_policy(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.models.ai_governance_complete import AIAuditLog, AIPolicy
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc
    from core.tenant_context import writer_tenant

    # The policies API (AIPolicyCreate.rules) and every reader expect one object;
    # a list stored here made GET /ai-governance/policies fail for the tenant.
    if not isinstance(arguments.get("rules"), dict):
        raise ToolExecutionError("rules must be an object, e.g. {\"toxicity_threshold\": 0.8}")

    tenant_id = writer_tenant(db)
    policy = AIPolicy(
        name=arguments["name"],
        description=arguments.get("description"),
        policy_type=arguments["policy_type"],
        rules=arguments["rules"],
        applies_to=arguments.get("applies_to") or [],
        severity=arguments.get("severity", "medium"),
        enabled=bool(arguments.get("enabled", True)),
        resource_metadata=arguments.get("resource_metadata") or {},
        tenant_id=tenant_id,
    )
    db.add(policy)
    await db.commit()
    await db.refresh(policy)

    # Mirror the endpoint behavior: create an audit log for the creation
    try:
        audit = AIAuditLog(
            tenant_id=tenant_id,
            action="policy_created",
            user_id=user_id,
            details={
                "policy_id": str(policy.id),
                "policy_name": policy.name,
                "policy_type": policy.policy_type,
            },
            status="success",
        )
        db.add(audit)
        await db.commit()
    except Exception as e:
        logger.warning("Failed to log policy creation: %s", e)

    return {
        "id": str(policy.id),
        "name": policy.name,
        "policy_type": policy.policy_type,
        "severity": policy.severity,
        "enabled": policy.enabled,
        "tenant_id": policy.tenant_id,
        "created_at": str(policy.created_at),
    }


async def _handle_get_ai_audit_logs(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    from datetime import datetime

    from sqlalchemy import select

    try:
        from aictrlnet_business.models.ai_governance_complete import AIAuditLog
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc

    # The caller's own tenant only (the table is under forced RLS too). writer_tenant never
    # falls back: a call with no tenant bound is refused rather than read as default-tenant.
    from core.tenant_context import WriterTenantUnbound, writer_tenant
    try:
        tenant_id = writer_tenant(db)
    except WriterTenantUnbound as exc:
        raise ToolExecutionError("No tenant is bound to this call") from exc

    query = select(AIAuditLog).where(AIAuditLog.tenant_id == tenant_id)
    if arguments.get("action"):
        query = query.where(AIAuditLog.action == arguments["action"])
    if arguments.get("model_id"):
        query = query.where(AIAuditLog.model_id == arguments["model_id"])
    if arguments.get("user_id"):
        query = query.where(AIAuditLog.user_id == arguments["user_id"])
    if arguments.get("status"):
        query = query.where(AIAuditLog.status == arguments["status"])
    if arguments.get("start_date"):
        try:
            start = datetime.fromisoformat(arguments["start_date"].replace("Z", "+00:00"))
            query = query.where(AIAuditLog.timestamp >= start)
        except ValueError:
            raise ToolExecutionError("Invalid start_date; use ISO-8601")
    if arguments.get("end_date"):
        try:
            end = datetime.fromisoformat(arguments["end_date"].replace("Z", "+00:00"))
            query = query.where(AIAuditLog.timestamp <= end)
        except ValueError:
            raise ToolExecutionError("Invalid end_date; use ISO-8601")

    limit = min(int(arguments.get("limit", 100)), 1000)
    offset = int(arguments.get("offset", 0))
    query = query.order_by(AIAuditLog.timestamp.desc()).limit(limit).offset(offset)

    logs = (await db.execute(query)).scalars().all()
    return {
        "logs": [
            {
                "id": str(log.id),
                "action": log.action,
                "user_id": log.user_id,
                "model_id": getattr(log, "model_id", None),
                "status": log.status,
                "details": getattr(log, "details", None),
                "timestamp": str(getattr(log, "timestamp", "")),
            }
            for log in logs
        ],
        "count": len(logs),
        "limit": limit,
        "offset": offset,
    }


async def _handle_list_violations(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.governance import GovernanceService
    except ImportError as exc:
        raise ToolExecutionError(
            "This tool requires the Business edition or higher"
        ) from exc
    from core.tenant_context import get_current_tenant_id

    svc = GovernanceService(db)
    tenant_id = get_current_tenant_id()
    violations = await svc.list_violations(
        skip=int(arguments.get("offset", 0)),
        limit=min(int(arguments.get("limit", 100)), 1000),
        policy_id=arguments.get("policy_id"),
        severity=arguments.get("severity"),
        resolved=arguments.get("resolved"),
        tenant_id=tenant_id,
    )
    return {
        "violations": [
            {
                "id": str(v.id),
                "policy_id": str(v.policy_id) if v.policy_id else None,
                "resource_type": getattr(v, "resource_type", None),
                "resource_id": getattr(v, "resource_id", None),
                "violation_type": getattr(v, "violation_type", None),
                "details": getattr(v, "details", None),
                "severity": getattr(v, "severity", None),
                "resolved": getattr(v, "resolved", False),
                "resolved_at": str(getattr(v, "resolved_at", "")) if getattr(v, "resolved_at", None) else None,
                "resolved_by": getattr(v, "resolved_by", None),
                "created_at": str(getattr(v, "created_at", "")),
            }
            for v in violations
        ],
        "count": len(violations),
    }


# ---------------------------------------------------------------------------
# Wave 3 handlers — trial metering surface
# ---------------------------------------------------------------------------


async def _handle_get_trial_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Combined usage + limits + upgrade prompts for the caller's tenant.

    Also pulls the MCP-layer meter counters (mcp_meters table) so
    llm_calls and browser_actions totals match what the metering
    decorator is actually charging.
    """
    from datetime import datetime, timezone

    from sqlalchemy import text

    from core.tenant_context import get_current_tenant_id
    from services.usage_service import UsageService

    tenant_id = get_current_tenant_id() or "community"
    svc = UsageService(db)

    # 1. Community edition usage + limits + upgrade prompts
    try:
        status = await svc.get_usage_status(tenant_id)
        status_payload = (
            status.model_dump() if hasattr(status, "model_dump")
            else status.dict() if hasattr(status, "dict")
            else {"status": str(status)}
        )
    except Exception as e:
        logger.warning("get_usage_status failed: %s", e)
        status_payload = {"error": "usage_status_unavailable", "message": str(e)}

    # 2. MCP-layer meter counters (llm_calls, browser_actions) — the
    # canonical answer to v11.2 "trial metering works through MCP".
    meters: Dict[str, Dict[str, Any]] = {}
    try:
        rows = (
            await db.execute(
                text(
                    """
                    SELECT meter, counter, limit_override, period_start, period_end
                    FROM mcp_meters
                    WHERE tenant_id = :t
                      AND period_start = date_trunc('month', now())
                    """
                ),
                {"t": tenant_id},
            )
        ).all()
        for meter, counter, limit_override, period_start, period_end in rows:
            meters[meter] = {
                "used": int(counter),
                "limit_override": int(limit_override) if limit_override is not None else None,
                "period_start": str(period_start),
                "period_end": str(period_end),
            }
    except Exception as e:
        logger.warning("mcp_meters lookup failed: %s", e)

    # 3. Default limits from the metering config so the response is
    # self-contained (no need for the caller to look up DEFAULT_LIMITS).
    from .metering import DEFAULT_LIMITS
    # Edition is carried on the user's plan; re-resolve via plan_gate
    # to keep the service consistent with the gate's decisions.
    from .plan_gate import PlanService

    plan_svc = PlanService(db)
    edition = await plan_svc.get_effective_edition(tenant_id)
    default_limits = DEFAULT_LIMITS.get(edition, DEFAULT_LIMITS["community"])

    # Merge: ensure every configured meter appears even if no usage yet
    for meter, limit in default_limits.items():
        entry = meters.get(meter, {"used": 0, "limit_override": None})
        effective_limit = entry.get("limit_override") or limit
        entry["limit"] = int(effective_limit)
        entry["remaining"] = max(0, int(effective_limit) - entry["used"])
        entry["percent_used"] = (
            round(entry["used"] * 100.0 / effective_limit, 2)
            if effective_limit
            else 0.0
        )
        meters[meter] = entry

    over_80 = [m for m, e in meters.items() if e.get("percent_used", 0) >= 80]
    upgrade_url = None
    if over_80 or status_payload.get("needs_upgrade"):
        upgrade_url = f"/pricing?from={edition}&reason=trial_threshold"

    return {
        "edition": edition,
        "tenant_id": tenant_id,
        "mcp_meters": meters,
        "status": status_payload,
        "upgrade_url": upgrade_url,
        "as_of": datetime.now(timezone.utc).isoformat(),
    }


async def _handle_get_usage_report(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Per-resource usage aggregation over a rolling window.

    Pulls from usage_tracking (if present — Business+ detail) and falls
    back to the basic_usage_metrics snapshot if not. Scoped to the
    caller's tenant only.
    """
    from datetime import datetime, timedelta

    from sqlalchemy import text

    from core.tenant_context import get_current_tenant_id

    tenant_id = get_current_tenant_id() or "community"
    days = max(1, min(int(arguments.get("days", 30)), 90))
    since = datetime.utcnow() - timedelta(days=days)  # usage_tracking.timestamp is naive UTC
    resource_filter = arguments.get("resource_type")

    # Per-day per-resource breakdown. usage_tracking is Business-edition
    # (detailed); skip gracefully if the table isn't there.
    breakdown: list = []
    by_resource: Dict[str, float] = {}
    total = 0.0
    source = "usage_tracking"
    try:
        sql = """
            SELECT date_trunc('day', timestamp) AS day,
                   resource_type,
                   SUM(quantity) AS qty
            FROM usage_tracking
            WHERE tenant_id = :t
              AND timestamp >= :since
        """
        params = {"t": tenant_id, "since": since}
        if resource_filter:
            sql += " AND resource_type = :rt"
            params["rt"] = resource_filter
        sql += " GROUP BY day, resource_type ORDER BY day DESC, resource_type"

        # A savepoint: a missing table must not abort the transaction the fallback uses.
        async with db.begin_nested():
            rows = (await db.execute(text(sql), params)).all()
        for day, resource_type, qty in rows:
            breakdown.append(
                {
                    "day": str(day),
                    "resource_type": resource_type,
                    "quantity": float(qty),
                }
            )
            by_resource[resource_type] = by_resource.get(resource_type, 0.0) + float(qty)
            total += float(qty)
    except Exception as e:
        logger.info("usage_tracking unavailable (%s); falling back to basic metrics", e)
        source = "basic_usage_metrics"
        # Fall back to current snapshot
        try:
            from services.usage_service import UsageService

            usage = await UsageService(db).get_current_usage(tenant_id)
            snapshot = (
                usage.model_dump() if hasattr(usage, "model_dump")
                else usage.dict() if hasattr(usage, "dict")
                else {}
            )
            for k, v in snapshot.items():
                if isinstance(v, (int, float)) and k not in ("id",):
                    by_resource[k] = float(v)
                    total += float(v)
        except Exception as e2:
            logger.warning("basic_usage_metrics fallback failed: %s", e2)

    return {
        "tenant_id": tenant_id,
        "days": days,
        "source": source,
        "total": total,
        "by_resource": by_resource,
        "breakdown": breakdown,
        "resource_filter": resource_filter,
    }


# ---------------------------------------------------------------------------
# Wave 4 handlers — horizontal business + living platform
# ---------------------------------------------------------------------------


# ---- Tasks ----

def _task_to_dict(t) -> Dict[str, Any]:
    return {
        "id": str(getattr(t, "id", "")),
        "name": getattr(t, "name", None),
        "description": getattr(t, "description", None),
        "status": getattr(t, "status").value if hasattr(getattr(t, "status", None), "value") else str(getattr(t, "status", "")),
        "metadata": getattr(t, "task_metadata", None),
        "created_at": str(getattr(t, "created_at", "")),
    }


async def _handle_create_task(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.task_service import TaskService

    svc = TaskService(db)
    task = await svc.create_task(
        name=arguments["name"],
        description=arguments.get("description", ""),
        metadata=arguments.get("metadata"),
    )
    return _task_to_dict(task)


async def _handle_list_tasks(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.task_service import TaskService

    svc = TaskService(db)
    from core.tenant_context import get_current_tenant_id

    filters = {"tenant_id": get_current_tenant_id()}
    if arguments.get("status"):
        filters["status"] = arguments["status"]
    tasks = await svc.list_tasks(
        filters=filters,
        limit=min(int(arguments.get("limit", 100)), 500),
        offset=int(arguments.get("offset", 0)),
    )
    return {"tasks": [_task_to_dict(t) for t in tasks], "count": len(tasks)}


async def _handle_get_task(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from models.community_complete import Task
    from services.task_service import TaskService

    await _require_tenant_row(db, Task, arguments["task_id"], "Task")
    svc = TaskService(db)
    task = await svc.get_task(arguments["task_id"])
    if not task:
        raise ToolExecutionError(f"Task {arguments['task_id']} not found")
    return _task_to_dict(task)


async def _handle_update_task(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from core.exceptions import NotFoundError
    from models.community_complete import Task
    from services.task_service import TaskService

    await _require_tenant_row(db, Task, arguments["task_id"], "Task")
    svc = TaskService(db)
    try:
        task = await svc.update_task(
            task_id=arguments["task_id"],
            name=arguments.get("name"),
            description=arguments.get("description"),
            status=arguments.get("status"),
            metadata=arguments.get("metadata"),
        )
    except NotFoundError as e:
        raise ToolExecutionError(str(e)) from e
    return _task_to_dict(task)


async def _handle_complete_task(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from datetime import datetime

    from core.exceptions import NotFoundError
    from models.community_complete import Task
    from services.task_service import TaskService

    await _require_tenant_row(db, Task, arguments["task_id"], "Task")
    svc = TaskService(db)
    meta = {"completed_at": datetime.utcnow().isoformat()}
    if arguments.get("result") is not None:
        meta["result"] = arguments["result"]
    try:
        task = await svc.update_task(
            task_id=arguments["task_id"], status="completed", metadata=meta
        )
    except NotFoundError as e:
        raise ToolExecutionError(str(e)) from e
    return _task_to_dict(task)


# ---- Memory (in-memory per-user dict, Community) ----
# Replicates the semantics of editions/community/src/api/v1/endpoints/memory_basic.py.
# Uses a module-local store — same process-scoped lifetime as the HTTP endpoint.

_MCP_MEMORY_STORE: Dict[str, Dict[str, Any]] = {}
_MCP_MEMORY_MAX_KEYS = 1000
_MCP_MEMORY_MAX_SIZE = 10 * 1024 * 1024  # 10 MB


def _mcp_user_memory(user_id: str) -> Dict[str, Any]:
    return _MCP_MEMORY_STORE.setdefault(user_id, {})


def _mcp_memory_size(values: Dict[str, Any]) -> int:
    return sum(len(str(v)) for v in values.values())


async def _handle_get_memory(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    mem = _mcp_user_memory(user_id)
    key = arguments["key"]
    return {"key": key, "value": mem.get(key), "exists": key in mem}


async def _handle_set_memory(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    mem = _mcp_user_memory(user_id)
    key = arguments["key"]
    value = arguments["value"]
    projected = dict(mem)
    projected[key] = value
    if len(projected) > _MCP_MEMORY_MAX_KEYS:
        raise ToolExecutionError(f"Memory key limit exceeded ({_MCP_MEMORY_MAX_KEYS})")
    if _mcp_memory_size(projected) > _MCP_MEMORY_MAX_SIZE:
        raise ToolExecutionError("Memory size limit exceeded (10 MB)")
    mem[key] = value
    return {"key": key, "stored": True, "total_keys": len(mem)}


async def _handle_delete_memory(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    mem = _mcp_user_memory(user_id)
    key = arguments["key"]
    existed = key in mem
    mem.pop(key, None)
    return {"key": key, "deleted": existed}


# ---- Conversations + Channels ----


async def _handle_list_conversations(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.conversation_service_registry import get_conversation_service_class

    svc = get_conversation_service_class()(db)
    sessions = await svc.get_active_sessions(user_id)
    # get_active_sessions returns either list or dict{"sessions": [...]}
    if isinstance(sessions, dict):
        sessions_list = sessions.get("sessions") or []
    else:
        sessions_list = list(sessions or [])
    return {
        "sessions": [
            {
                "id": str(getattr(s, "id", "") or (s.get("id") if isinstance(s, dict) else "")),
                "created_at": str(
                    getattr(s, "created_at", "")
                    or (s.get("created_at") if isinstance(s, dict) else "")
                ),
                "channel": getattr(s, "channel", None)
                or (s.get("channel") if isinstance(s, dict) else None),
            }
            for s in sessions_list
        ],
        "count": len(sessions_list),
    }


async def _handle_get_conversation(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import desc, select

    from models.conversation import ConversationMessage, ConversationSession

    session_id = arguments["session_id"]
    limit = min(int(arguments.get("message_limit", 50)), 500)

    # Only the caller's own conversations: RLS isolates tenants, not users.
    session = (
        await db.execute(
            select(ConversationSession).where(
                ConversationSession.id == session_id,
                ConversationSession.user_id == user_id,
            )
        )
    ).scalar_one_or_none()
    if not session:
        raise ToolExecutionError(f"Conversation {session_id} not found")

    msgs = (
        await db.execute(
            select(ConversationMessage)
            .where(ConversationMessage.session_id == session_id)
            .order_by(desc(ConversationMessage.timestamp))
            .limit(limit)
        )
    ).scalars().all()

    return {
        "id": str(session.id),
        "user_id": getattr(session, "user_id", None),
        "created_at": str(getattr(session, "started_at", "")),
        "messages": [
            {
                "id": str(getattr(m, "id", "")),
                "role": getattr(m, "role", None),
                "content": getattr(m, "content", None),
                "created_at": str(getattr(m, "timestamp", "")),
            }
            for m in reversed(msgs)  # oldest first
        ],
    }


async def _handle_list_linked_channels(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    try:
        from api.v1.endpoints.channel_link import list_linked_channels

        # The endpoint takes user_id + db; duck-type current_user arg
        class _U:
            def __init__(self, uid):
                self.id = uid

        result = await list_linked_channels(current_user=_U(user_id), db=db)
    except Exception as e:
        logger.info("channel_link service unavailable: %s", e)
        return {"channels": [], "available": False}
    if isinstance(result, dict):
        return result
    return {"channels": result, "count": len(result) if hasattr(result, "__len__") else 0}


async def _handle_request_channel_link_code(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from fastapi import HTTPException

    try:
        from api.v1.endpoints.channel_link import request_link_code
        from schemas.channel_link import ChannelLinkRequest

        class _U:
            def __init__(self, uid):
                self.id = uid

        result = await request_link_code(
            body=ChannelLinkRequest(channel_type=arguments["channel_type"]),
            db=db,
            current_user=_U(user_id),
        )
        if isinstance(result, dict):
            return result
        if hasattr(result, "model_dump"):
            return result.model_dump()
        return {"code": str(result)}
    except HTTPException as e:
        raise ToolExecutionError(str(e.detail)) from e
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "request a channel link code", e)) from None


async def _handle_unlink_channel(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from fastapi import HTTPException

    try:
        from api.v1.endpoints.channel_link import unlink_channel
        from schemas.channel_link import ChannelUnlinkRequest

        class _U:
            def __init__(self, uid):
                self.id = uid

        result = await unlink_channel(
            body=ChannelUnlinkRequest(
                channel_type=arguments["channel_type"],
                channel_user_id=arguments["channel_user_id"],
            ),
            db=db,
            current_user=_U(user_id),
        )
        if isinstance(result, dict):
            return result
        if hasattr(result, "model_dump"):
            return result.model_dump()
        return {"unlinked": True}
    except HTTPException as e:
        raise ToolExecutionError(str(e.detail)) from e
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "unlink the channel", e)) from None


async def _handle_send_channel_message(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Deliver a message to one of the caller's own linked channel accounts.
    Ownership is enforced through list_linked_channels: a recipient that is not
    the caller's linked identity on that channel is rejected."""
    from services import channel_outbound

    linked = await _handle_list_linked_channels({}, db, user_id)
    channels = linked.get("channels") or []
    wanted = arguments["channel_type"].lower()

    def _field(c, name):
        return c.get(name) if isinstance(c, dict) else getattr(c, name, None)

    matches = [c for c in channels if _field(c, "channel_type") == wanted]
    if not matches:
        raise ToolExecutionError(
            f"No linked channel of type '{wanted}' — link it first via "
            f"request_channel_link_code"
        )
    recipient = arguments.get("channel_user_id")
    if recipient:
        if recipient not in {_field(c, "channel_user_id") for c in matches}:
            raise ToolExecutionError(
                f"'{recipient}' is not one of your linked {wanted} accounts"
            )
    else:
        recipient = _field(matches[0], "channel_user_id")

    delivery = await channel_outbound.send_text(wanted, recipient, arguments["message"])
    if not delivery.delivered:
        raise ToolExecutionError(f"Message not delivered: {delivery.reason}")
    return {"delivered": True, "channel_type": wanted, "channel_user_id": recipient}


async def _handle_list_notifications(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from sqlalchemy import desc, select

        from aictrlnet_business.models.notification import Notification  # type: ignore
    except Exception:
        return {"notifications": [], "available": False}

    query = select(Notification).where(Notification.user_id == user_id)
    if arguments.get("unread_only"):
        query = query.where(Notification.is_read == False)  # noqa: E712
    query = (
        query.order_by(desc(Notification.created_at))
        .limit(min(int(arguments.get("limit", 50)), 200))
        .offset(int(arguments.get("offset", 0)))
    )
    rows = (await db.execute(query)).scalars().all()
    return {
        "notifications": [
            {
                "id": str(getattr(n, "id", "")),
                "type": getattr(n, "type", None),
                "title": getattr(n, "title", None),
                "body": n.message,
                "read": n.is_read,
                "created_at": str(getattr(n, "created_at", "")),
            }
            for n in rows
        ],
        "count": len(rows),
    }


async def _handle_mark_notification_read(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from datetime import datetime

        from sqlalchemy import select

        from aictrlnet_business.models.notification import Notification  # type: ignore
    except Exception:
        return {"marked": False, "available": False}

    n = (
        await db.execute(
            select(Notification).where(
                Notification.id == arguments["notification_id"],
                Notification.user_id == user_id,
            )
        )
    ).scalar_one_or_none()
    if not n:
        raise ToolExecutionError(
            f"Notification {arguments['notification_id']} not found"
        )
    n.is_read = True
    n.read_at = datetime.utcnow()
    await db.commit()
    return {"id": str(n.id), "marked": True}


# ---- Knowledge ----


async def _handle_query_knowledge(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "query")

    from services.knowledge.knowledge_retrieval_service import KnowledgeRetrievalService

    svc = KnowledgeRetrievalService(db)
    try:
        results = await svc.find_relevant_knowledge(
            query=arguments["query"],
            context=arguments.get("context"),
            limit=min(int(arguments.get("limit", 5)), 20),
        )
    except Exception as e:
        return {"results": [], "count": 0, "error": failure_message(logger, "query knowledge", e)}

    def _to_dict(r):
        if hasattr(r, "model_dump"):
            return r.model_dump()
        if hasattr(r, "dict"):
            return r.dict()
        if hasattr(r, "__dict__"):
            d = {}
            for k, v in r.__dict__.items():
                try:
                    import json as _j
                    _j.dumps(v)
                    d[k] = v
                except Exception:
                    d[k] = str(v)
            return d
        return {"content": str(r)}

    return {
        "results": [_to_dict(r) for r in results],
        "count": len(results) if hasattr(results, "__len__") else 0,
    }


async def _handle_suggest_next_actions(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.knowledge.knowledge_retrieval_service import KnowledgeRetrievalService

    svc = KnowledgeRetrievalService(db)
    actions = await svc.suggest_next_actions(
        current_action=arguments["current_action"],
        context=arguments.get("context"),
    )
    return {"suggestions": actions}


async def _handle_get_capabilities_summary(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.knowledge.knowledge_retrieval_service import KnowledgeRetrievalService

    svc = KnowledgeRetrievalService(db)
    summary = await svc.get_capabilities_summary()
    return {"summary": summary}


# ---- Templates ----


async def _handle_search_templates(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from schemas.workflow_templates import TemplateListRequest
    from services.workflow_template_service import create_workflow_template_service

    svc = create_workflow_template_service()
    request = TemplateListRequest(
        category=arguments.get("category"),
        search=arguments.get("query"),
        limit=min(int(arguments.get("limit", 20)), 100),
        skip=0,
    )
    templates, total = await svc.list_templates(
        db=db, user_id=user_id, request=request
    )
    return {
        "templates": [
            {
                "id": str(t.id),
                "name": t.name,
                "description": getattr(t, "description", ""),
                "category": getattr(t, "category", ""),
                "complexity": getattr(t, "complexity", None),
            }
            for t in templates
        ],
        "total": total,
    }


async def _handle_instantiate_template(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from services.workflow_template_service import create_workflow_template_service
    from schemas.workflow_templates import InstantiateTemplateRequest

    svc = create_workflow_template_service()
    # instantiate_template on the service creates a workflow from the template;
    # method name may vary — try the canonical one first.
    method = (
        getattr(svc, "instantiate_template", None)
        or getattr(svc, "create_from_template", None)
    )
    if not method:
        raise ToolExecutionError("Template instantiation not available in this edition")

    template_id = arguments["template_id"]
    # InstantiateTemplateRequest.name is required (min_length=1). Synthesize a
    # readable fallback when the MCP caller didn't supply one — avoids a DB
    # round-trip just to fetch the template's display name.
    resolved_name = arguments.get("name") or f"Template instance {str(template_id)[:8]}"
    request = InstantiateTemplateRequest(
        name=resolved_name,
        description=arguments.get("description"),
        parameters=arguments.get("parameters") or {},
    )
    workflow = await method(
        db=db,
        template_id=template_id,
        user_id=user_id,
        request=request,
    )
    # Service returns a dict with keys workflow_id/workflow_name; ORM
    # objects from older code paths use .id/.name. Handle both shapes.
    if isinstance(workflow, dict):
        wf_id = workflow.get("workflow_id") or workflow.get("id")
        wf_name = workflow.get("workflow_name") or workflow.get("name")
    else:
        wf_id = getattr(workflow, "id", None)
        wf_name = getattr(workflow, "name", None)
    return {
        "workflow_id": str(wf_id) if wf_id is not None else None,
        "name": wf_name,
        "template_id": template_id,
        **({"warning": workflow["warning"]} if isinstance(workflow, dict) and workflow.get("warning") else {}),
    }


# ---- Files ----


async def _handle_upload_file(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Stage a base64-encoded file and return its file_id — the same staging
    as POST /file-upload/upload (services/file_staging.py): type allow-list,
    size cap, magic-byte check, governance and audit, optional workflow run."""
    import base64

    from services.file_staging import MAX_FILE_SIZE, UploadRejected, stage_upload

    encoded = arguments["content_base64"]
    if len(encoded) > (MAX_FILE_SIZE // 3 + 1) * 4:  # refuse before decoding an oversized payload
        raise ToolExecutionError(f"File too large. Max size: {MAX_FILE_SIZE // (1024 * 1024)} MB")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as e:
        raise ToolExecutionError("Invalid base64 content") from None
    if arguments.get("workflow_id"):
        from models.community_complete import WorkflowDefinition

        await _require_tenant_row(db, WorkflowDefinition, arguments["workflow_id"], "Workflow")
    try:
        staged = await stage_upload(
            db, user_id, arguments["filename"], arguments.get("content_type"), raw,
            workflow_id=arguments.get("workflow_id"), source="mcp_upload",
        )
    except UploadRejected as e:
        raise ToolExecutionError(e.detail) from e
    return {**staged, "file_id": str(staged["file_id"]), "workflow_id": arguments.get("workflow_id")}


async def _handle_list_staged_files(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from datetime import datetime
    from sqlalchemy import desc, select

    try:
        from models import StagedFile
    except ImportError:
        return {"files": [], "available": False}

    rows = (
        await db.execute(
            select(StagedFile)
            .where(StagedFile.user_id == user_id)
            .where(StagedFile.expires_at > datetime.utcnow())  # naive UTC column
            .order_by(desc(StagedFile.created_at))
            .limit(min(int(arguments.get("limit", 50)), 500))
            .offset(int(arguments.get("offset", 0)))
        )
    ).scalars().all()
    return {
        "files": [
            {
                "file_id": str(f.id),
                "filename": f.filename,
                "content_type": f.content_type,
                "file_size": f.file_size,
                "created_at": str(getattr(f, "created_at", "")),
            }
            for f in rows
        ],
        "count": len(rows),
    }


async def _handle_get_staged_file(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import base64
    from datetime import datetime
    from sqlalchemy import select

    try:
        from models import StagedFile
    except ImportError:
        raise ToolExecutionError("StagedFile model unavailable")

    f = (
        await db.execute(
            select(StagedFile).where(
                StagedFile.id == arguments["file_id"],
                StagedFile.user_id == user_id,  # IDOR defense
                StagedFile.expires_at > datetime.utcnow(),  # naive UTC column
            )
        )
    ).scalar_one_or_none()
    if not f:
        raise ToolExecutionError(f"File {arguments['file_id']} not found")

    out: Dict[str, Any] = {
        "file_id": str(f.id),
        "filename": f.filename,
        "content_type": f.content_type,
        "file_size": f.file_size,
        "created_at": str(getattr(f, "created_at", "")),
    }
    if arguments.get("include_content"):
        def _read_content():
            with open(f.storage_path, "rb") as fh:
                return base64.b64encode(fh.read()).decode("ascii")

        try:
            out["content_base64"] = await asyncio.to_thread(_read_content)
        except Exception as e:
            raise ToolExecutionError(failure_message(logger, "read the file content", e)) from None
    return out


# ---- Data Quality ----


async def _handle_assess_data_quality(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    try:
        from services.data_quality_service import DataQualityService
    except ImportError:
        return {"score": None, "available": False, "message": "Data quality service not installed"}

    svc = DataQualityService(db)
    assess = getattr(svc, "assess", None) or getattr(svc, "assess_quality", None)
    if not assess:
        return {"score": None, "available": False}
    result = await assess(
        data=arguments["data"],
        dimensions=arguments.get("dimensions"),
        rules=arguments.get("rules"),
    )
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "dict"):
        return result.dict()
    return {"result": result}


async def _handle_list_quality_dimensions(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    # Static dimension catalog — matches the DIMENSIONS referenced by
    # community data-quality endpoints.
    return {
        "dimensions": [
            {"name": "accuracy", "description": "Values match real-world truth"},
            {"name": "completeness", "description": "No missing values where expected"},
            {"name": "consistency", "description": "Values agree across records"},
            {"name": "timeliness", "description": "Values are current + up-to-date"},
            {"name": "uniqueness", "description": "No unintended duplicates"},
            {"name": "validity", "description": "Values conform to schema/format"},
        ]
    }


# ---- Agents ----


async def _handle_list_agents(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from sqlalchemy import select

        from aictrlnet_business.models.enhanced_agent import EnhancedAgent  # type: ignore
        from core.tenant_context import get_current_tenant_id
    except ImportError:
        return {"agents": [], "available": False, "status": "feature_pending"}

    query = select(EnhancedAgent).where(EnhancedAgent.tenant_id == get_current_tenant_id())
    if arguments.get("agent_type"):
        query = query.where(EnhancedAgent.agent_type == arguments["agent_type"])
    if arguments.get("enabled_only"):
        query = query.where(EnhancedAgent.is_active == True)  # noqa: E712
    query = (
        query.order_by(EnhancedAgent.name)
        .limit(min(int(arguments.get("limit", 50)), 500))
        .offset(int(arguments.get("offset", 0)))
    )
    rows = (await db.execute(query)).unique().scalars().all()
    return {
        "agents": [
            {
                "id": str(a.id),
                "name": a.name,
                "agent_type": a.agent_type,
                "enabled": bool(a.is_active),
                "description": a.description,
                "department": a.department,
                "autonomy_level": a.autonomy_level,
            }
            for a in rows
        ],
        "count": len(rows),
    }


async def _load_tenant_agent(db: AsyncSession, agent_id: str):
    """EnhancedAgent by id, scoped to the current tenant. Raises if absent."""
    from sqlalchemy import select

    from aictrlnet_business.models.enhanced_agent import EnhancedAgent  # type: ignore
    from core.tenant_context import get_current_tenant_id

    agent = (
        await db.execute(
            select(EnhancedAgent).where(
                EnhancedAgent.id == agent_id,
                EnhancedAgent.tenant_id == get_current_tenant_id(),
            )
        )
    ).unique().scalar_one_or_none()
    if not agent:
        raise ToolExecutionError(f"Agent {agent_id} not found in tenant")
    return agent


async def _load_writable_agent(db: AsyncSession, agent_id: str, caller: "MCPCaller"):
    """An agent the caller may change: one of its tenant's, or a system agent for an
    administrator. System agents are the catalogue every tenant uses."""
    from sqlalchemy import and_, or_, select

    from aictrlnet_business.models.enhanced_agent import EnhancedAgent  # type: ignore
    from core.tenant_context import DEFAULT_TENANT_ID, get_current_tenant_id

    agent = (
        await db.execute(
            select(EnhancedAgent).where(
                EnhancedAgent.id == agent_id,
                or_(
                    EnhancedAgent.tenant_id == get_current_tenant_id(),
                    and_(EnhancedAgent.is_system.is_(True),
                         EnhancedAgent.tenant_id == DEFAULT_TENANT_ID),
                ),
            )
        )
    ).unique().scalar_one_or_none()
    if not agent:
        raise ToolExecutionError(f"Agent {agent_id} not found in tenant")
    if agent.is_system and not caller.is_superuser:
        raise ToolExecutionError("System agents can only be changed by an administrator")
    return agent


async def _handle_get_agent_capabilities(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "agent_id")
    _ensure_business_sys_path()
    try:
        agent = await _load_tenant_agent(db, arguments["agent_id"])
    except ImportError:
        raise ToolExecutionError("Agent registry requires the Business edition")
    return {
        "id": str(agent.id),
        "name": agent.name,
        "agent_type": agent.agent_type,
        "capabilities": [
            {"name": c.name, "description": c.description}
            for c in (agent.capabilities or [])
        ],
        "skills": list(agent.skills or []),
        "enabled": bool(agent.is_active),
        "autonomy_level": agent.autonomy_level,
    }


async def _handle_set_agent_autonomy(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    _require(arguments, "agent_id", "autonomy_level")
    level = int(arguments["autonomy_level"])
    if not 0 <= level <= 100:
        raise ToolExecutionError("autonomy_level must be 0-100")

    _ensure_business_sys_path()
    try:
        agent = await _load_writable_agent(db, arguments["agent_id"], _principal(caller, user_id))
    except ImportError:
        raise ToolExecutionError("Agent registry requires the Business edition")

    from core.autonomy_audit import audit_autonomy_change
    from core.tenant_context import get_current_tenant_id

    previous = agent.autonomy_level
    agent.autonomy_level = level
    audit_autonomy_change(
        db, scope="agent", target_id=agent.id, tenant_id=get_current_tenant_id(),
        actor_id=_principal(caller, user_id).user_id, before={"autonomy_level": previous},
        after={"autonomy_level": level}, via="mcp")
    await db.commit()
    return {"id": str(agent.id), "autonomy_level": level, "previous_autonomy_level": previous}


async def _handle_execute_agent(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "agent_id", "prompt")
    _ensure_business_sys_path()

    # Business executor when present (memory, tools, framework routing);
    # Community's basic executor otherwise. Same execute_agent signature.
    from core.tenant_context import get_current_tenant_id

    # The Business executor looks the agent up again by name: limit that to the caller's tenant (and
    # the platform's system agents), so another tenant's agent of the same name never runs.
    scope: Dict[str, Any] = {}
    try:
        from aictrlnet_business.services.agent_execution_enhanced import (  # type: ignore
            EnhancedAgentExecutor as _Executor,
        )
        scope = {"tenant_id": get_current_tenant_id()}
    except ImportError:
        from services.agent_execution_basic import BasicAgentExecutor as _Executor

    agent = await _load_tenant_agent(db, arguments["agent_id"])

    task = {
        "type": "mcp_request",
        "prompt": arguments["prompt"],
        "input_data": arguments.get("input_data"),
    }
    result = await _Executor().execute_agent(
        db=db,
        user_id=user_id,
        agent_name=agent.name,
        task=task,
        **scope,
    )
    payload = result if isinstance(result, dict) else {"result": str(result)}
    payload["agent_id"] = str(agent.id)
    return payload


async def _handle_configure_agent_identity(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    """Update an agent's identity / behavioral_rules / proactive_triggers.

    Sanitizes user-submitted identity text via PromptContentValidator before
    persistence (per PROMPT_TEMPLATE_ARCHITECTURE_SPEC §6.2). Writes a
    PromptAuditLog row on Enterprise editions.
    """
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.models.enhanced_agent import EnhancedAgent  # type: ignore
        from aictrlnet_business.services.prompt_content_validator import PromptContentValidator  # type: ignore
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "load agent identity configuration", e)) from None

    agent_id = arguments.get("agent_id")
    if not agent_id:
        raise ToolExecutionError("agent_id is required")

    # Only the caller's tenant's agents, or a system agent for an administrator: this
    # looked the agent up by id alone, so any caller could rewrite any tenant's agent.
    agent = await _load_writable_agent(db, agent_id, _principal(caller, user_id))

    # Capture old values for the audit trail
    old_identity = dict(agent.identity or {})
    old_rules = dict(agent.behavioral_rules or {})
    old_triggers = dict(agent.proactive_triggers or {})

    validator = PromptContentValidator()

    # Shallow-merge: only payload keys are touched; inner None means delete.
    if "identity" in arguments and arguments["identity"] is not None:
        ident = dict(agent.identity or {})
        prose_fields = ("personality", "voice", "expertise_domain", "communication_style")
        for key, value in arguments["identity"].items():
            if value is None:
                ident.pop(key, None)
                continue
            if key in prose_fields and value:
                result = validator.validate(str(value), field_type="personality", max_length=500)
                if not result.valid:
                    raise ToolExecutionError(
                        f"identity.{key} rejected: {list(result.warnings or [])}"
                    )
                ident[key] = result.sanitized_text
            else:
                ident[key] = value
        agent.identity = ident

    if "behavioral_rules" in arguments and arguments["behavioral_rules"] is not None:
        rules = dict(agent.behavioral_rules or {})
        for key, value in arguments["behavioral_rules"].items():
            if value is None:
                rules.pop(key, None)
                continue
            if key in ("confirmation_required", "autonomous_actions") and not isinstance(value, list):
                raise ToolExecutionError(f"behavioral_rules.{key} must be a list")
            rules[key] = value
        agent.behavioral_rules = rules

    if "proactive_triggers" in arguments and arguments["proactive_triggers"] is not None:
        trig = dict(agent.proactive_triggers or {})
        for key, value in arguments["proactive_triggers"].items():
            if value is None:
                trig.pop(key, None)
                continue
            if key == "checks" and not isinstance(value, list):
                raise ToolExecutionError("proactive_triggers.checks must be a list")
            trig[key] = value
        agent.proactive_triggers = trig

    from datetime import datetime as _dt
    agent.updated_at = _dt.utcnow()
    await db.commit()

    # Enterprise audit — best-effort
    try:
        from aictrlnet_enterprise.models.prompt_governance import PromptAuditLog  # type: ignore
        from core.tenant_context import writer_tenant
        # The caller's tenant, as the REST endpoint does: system agents have no
        # organization, so keying on it left their edits unaudited.
        tenant_id = writer_tenant(db)
        if tenant_id:
            entry = PromptAuditLog(
                tenant_id=str(tenant_id),
                user_id=str(user_id),
                change_type="update",
                target="agent_identity",
                target_id=str(agent_id),
                old_value={
                    "identity": old_identity,
                    "behavioral_rules": old_rules,
                    "proactive_triggers": old_triggers,
                },
                new_value={
                    "identity": dict(agent.identity or {}),
                    "behavioral_rules": dict(agent.behavioral_rules or {}),
                    "proactive_triggers": dict(agent.proactive_triggers or {}),
                },
            )
            db.add(entry)
            await db.commit()
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"PromptAuditLog write failed for agent {agent_id}: {e}")

    return {
        "agent_id": str(agent.id),
        "name": agent.name,
        "identity": dict(agent.identity or {}),
        "behavioral_rules": dict(agent.behavioral_rules or {}),
        "proactive_triggers": dict(agent.proactive_triggers or {}),
    }


# ---- LLM Registry ----


async def _handle_list_llm_models(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Union of (a) adapter-discovered live models via LLMRegistryService
    and (b) the curated ai_models catalog in the DB. Adapter-discovered
    models reflect what's actually routable *right now*; the DB catalog
    is the list the org has approved/seeded, independent of adapter
    health. Either source alone is useful; both together give Claude a
    complete picture."""
    _ensure_business_sys_path()

    all_models: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()

    # Source 1 — live adapter discovery
    try:
        from aictrlnet_business.services.llm_registry import LLMRegistryService  # type: ignore
        svc = LLMRegistryService()
        for m in await svc.get_available_models():
            key = (m.get("provider") or "").lower() + "|" + (m.get("name") or m.get("id") or "").lower()
            if key in seen_keys:
                continue
            seen_keys.add(key)
            all_models.append({**m, "source": "adapter"})
    except Exception as e:
        logger.debug("LLM registry discovery skipped: %s", e)

    # Source 2 — curated DB catalog
    try:
        from sqlalchemy import select
        from aictrlnet_business.models.ai_governance_complete import AIModel  # type: ignore
        from core.tenant_context import writer_tenant
        rows = (await db.execute(select(AIModel).where(AIModel.readable_by(writer_tenant(db))))).scalars().all()
        for r in rows:
            key = (r.provider or "").lower() + "|" + (r.name or r.id or "").lower()
            if key in seen_keys:
                continue
            seen_keys.add(key)
            all_models.append({
                "id": r.id,
                "name": r.name,
                "provider": r.provider,
                "model_type": r.model_type,
                "version": r.version,
                "capabilities": r.capabilities or [],
                "configuration": r.configuration or {},
                "cost_per_token": r.cost_per_token,
                "status": r.status,
                "source": "catalog",
            })
    except Exception as e:
        logger.debug("AIModel catalog query skipped: %s", e)

    provider = arguments.get("provider")
    enabled_only = arguments.get("enabled_only", True)
    if provider:
        all_models = [m for m in all_models if (m.get("provider") or "").lower() == provider.lower()]
    if enabled_only:
        all_models = [m for m in all_models if (m.get("status") or "active").lower() not in ("disabled", "inactive")]

    return {"models": all_models, "count": len(all_models)}


async def _handle_get_llm_recommendation(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    task_type = arguments["task_type"]
    models: List[Dict[str, Any]] = []

    # Try live adapter discovery first
    try:
        from aictrlnet_business.services.llm_registry import LLMRegistryService  # type: ignore
        svc = LLMRegistryService()
        models = await svc.get_models_by_capability(task_type) or await svc.get_available_models()
    except Exception as e:
        logger.debug("LLM registry skipped: %s", e)

    # Fall back to curated DB catalog so recommendations still work even
    # when no adapter is currently healthy
    if not models:
        try:
            from sqlalchemy import select
            from aictrlnet_business.models.ai_governance_complete import AIModel  # type: ignore
            from core.tenant_context import writer_tenant
            rows = (await db.execute(select(AIModel).where(AIModel.readable_by(writer_tenant(db))))).scalars().all()
            for r in rows:
                caps = r.capabilities or []
                if task_type and caps and task_type not in caps:
                    # Still include — downstream filter will narrow
                    pass
                models.append({
                    "id": r.id,
                    "name": r.name,
                    "provider": r.provider,
                    "capabilities": caps,
                    "cost_per_token": r.cost_per_token,
                    "model_type": r.model_type,
                    "status": r.status,
                })
            # Prefer capability matches if any
            matched = [m for m in models if task_type in (m.get("capabilities") or [])]
            if matched:
                models = matched
        except Exception as e:
            logger.debug("AIModel catalog fallback skipped: %s", e)

    if not models:
        return {
            "recommendation": None,
            "candidates": [],
            "task_type": task_type,
            "available": False,
            "reason": "No LLM adapters healthy and ai_models catalog is empty",
        }

    constraints = arguments.get("constraints") or {}
    max_cost = constraints.get("max_cost")
    required_caps = set(constraints.get("required_capabilities") or [])

    def _matches(model: Dict[str, Any]) -> bool:
        cost = model.get("cost_per_token") or model.get("cost_per_1k_tokens")
        if max_cost is not None and cost is not None and cost > max_cost:
            return False
        if required_caps:
            caps = set(model.get("capabilities") or [])
            if not required_caps.issubset(caps):
                return False
        return True

    candidates = [m for m in models if _matches(m)] or models
    top = candidates[0]
    return {
        "recommendation": {
            "model_id": top.get("id"),
            "provider": top.get("provider"),
            "name": top.get("name") or top.get("model_name"),
            "reason": f"Top adapter-registered model for task_type='{task_type}'",
        },
        "candidates": candidates[:5],
        "task_type": task_type,
    }


# ---- Living Platform — Patterns ----


async def _handle_list_pattern_candidates(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.learning_loop_service import (  # type: ignore
            LearningLoopService,
        )
    except Exception:
        return {"candidates": [], "available": False}

    svc = LearningLoopService()
    min_conf = arguments.get("min_confidence")
    min_success_rate = (
        float(min_conf) if min_conf is not None else None
    )
    candidates = await svc.get_pattern_candidates(
        db=db,
        min_success_rate=min_success_rate,
    )
    limit = min(int(arguments.get("limit", 50)), 200)
    offset = int(arguments.get("offset", 0))
    sliced = candidates[offset : offset + limit]
    return {
        "candidates": [
            (c.model_dump() if hasattr(c, "model_dump")
             else c.dict() if hasattr(c, "dict")
             else {"id": str(getattr(c, "id", c))})
            for c in sliced
        ],
        "count": len(candidates),
    }


async def _handle_promote_pattern_to_template(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.learning_loop_service import (  # type: ignore
            LearningLoopService,
        )
    except Exception:
        raise ToolExecutionError("Learning loop service unavailable in this edition")

    try:
        return await LearningLoopService().promote_to_template(
            db, arguments["pattern_id"], user_id,
            template_name=arguments.get("template_name"), category=arguments.get("category"),
        )
    except InvalidRequest as e:
        raise ToolExecutionError(str(e)) from e
    except ValueError as e:
        raise ToolExecutionError(failure_message(logger, "promote the pattern", e)) from None


# ---- Living Platform — Org Discovery ----


async def _handle_org_discovery_scan(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Scan the caller's organization: the same scan as POST /org-discovery/scan."""
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.schemas.org_discovery import OrgScanRequest  # type: ignore
        from aictrlnet_business.services.org_discovery_service import (  # type: ignore
            OrgDiscoveryService,
        )
    except Exception:
        raise ToolExecutionError("Org discovery service unavailable")

    request = OrgScanRequest(**{k: arguments[k] for k in ("scan_type", "platforms", "depth") if k in arguments})
    from core.tenant_context import writer_tenant

    result = await OrgDiscoveryService(db).start_scan(request, writer_tenant(db), user_id=user_id)
    return result.model_dump()


def _org_tenant_id(db: AsyncSession) -> str:
    """Org discovery is one profile per tenant: the caller's tenant (the
    session's bound tenant, else the request's)."""
    from core.tenant_context import get_current_tenant_id

    return (getattr(db, "info", None) or {}).get("tenant_id") or get_current_tenant_id()


async def _handle_get_org_landscape(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.org_discovery_service import (  # type: ignore
            OrgDiscoveryService,
        )
    except Exception:
        return {"landscape": None, "available": False}

    landscape = await OrgDiscoveryService(db).get_landscape(_org_tenant_id(db))
    if hasattr(landscape, "model_dump"):
        return landscape.model_dump()
    if hasattr(landscape, "dict"):
        return landscape.dict()
    return {"landscape": landscape}


async def _handle_get_org_recommendations(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.org_discovery_service import (  # type: ignore
            OrgDiscoveryService,
        )
    except Exception:
        return {"recommendations": [], "available": False}

    recs = await OrgDiscoveryService(db).get_recommendations(_org_tenant_id(db))
    if hasattr(recs, "model_dump"):
        recs = recs.model_dump()
    elif hasattr(recs, "dict"):
        recs = recs.dict()
    # The service returns RecommendationsResponse with a 'recommendations' list;
    # legacy code expected a bare list. Tolerate either shape so the response
    # always carries a list.
    if isinstance(recs, dict) and "recommendations" in recs:
        return {
            "recommendations": recs["recommendations"],
            "total": recs.get("total", len(recs["recommendations"])),
        }
    if isinstance(recs, list):
        return {
            "recommendations": [
                (r.model_dump() if hasattr(r, "model_dump")
                 else r.dict() if hasattr(r, "dict")
                 else r)
                for r in recs
            ]
        }
    return {"recommendations": [recs] if recs else []}


# ---- Living Platform — Company Automation ----


async def _handle_automate_company(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Run Bobby's full company-automation orchestrator. Loads the
    matching industry pack automatically (or uses ``industry`` override)
    and returns the activation plan id + workflow/agent summary.
    """
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.schemas.company_automation import (  # type: ignore
            AutomateCompanyRequest,
        )
        from aictrlnet_business.services.company_automation_orchestrator import (  # type: ignore
            CompanyAutomationOrchestrator,
        )
    except Exception as e:
        raise ToolExecutionError(
            failure_message(logger, "load the company automation orchestrator", e)
        ) from None

    from uuid import UUID

    org_id = arguments.get("organization_id")
    try:
        org_uuid = UUID(org_id) if org_id else None
    except ValueError as e:
        raise ToolExecutionError("Invalid organization_id: not a UUID") from None

    request = AutomateCompanyRequest(
        request=arguments["request"],
        organization_id=org_uuid,
        use_bodaty_template=bool(arguments.get("use_bodaty_template", True)),
        industry_override=arguments.get("industry"),
    )

    orchestrator = CompanyAutomationOrchestrator()
    try:
        result = await orchestrator.automate_company(
            db=db, request=request, user_id=user_id
        )
    except InvalidRequest as e:
        raise ToolExecutionError(str(e)) from e
    except ValueError as e:
        raise ToolExecutionError(failure_message(logger, "automate the company", e)) from None

    payload = (
        result.model_dump() if hasattr(result, "model_dump")
        else result.dict() if hasattr(result, "dict")
        else (result if isinstance(result, dict) else {"result": str(result)})
    )
    # Normalize key names — the orchestrator returns activation_plan_id
    # but we advertise plan_id for the polling contract.
    if "activation_plan_id" in payload and "plan_id" not in payload:
        payload["plan_id"] = str(payload["activation_plan_id"])
    payload.setdefault("poll_tool", "get_company_automation_status")
    # Cast UUIDs so json.dumps in the protocol layer doesn't choke
    if "organization_id" in payload and payload["organization_id"] is not None:
        payload["organization_id"] = str(payload["organization_id"])
    if "activation_plan_id" in payload and payload["activation_plan_id"] is not None:
        payload["activation_plan_id"] = str(payload["activation_plan_id"])
    return payload


async def _handle_get_company_automation_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Query CompanyActivationPlan by id and return the status + phases.

    Mirrors the GET /plans/{plan_id} endpoint so Claude polls the same
    source of truth the HitLai UI does.
    """
    _ensure_business_sys_path()
    try:
        from sqlalchemy import select

        from aictrlnet_business.models.company_automation import (  # type: ignore
            CompanyActivationPlan,
        )
        from core.tenant_context import get_current_tenant_id
    except Exception:
        return {"status": "unavailable", "available": False}

    plan = (
        await db.execute(
            select(CompanyActivationPlan).where(
                CompanyActivationPlan.id == arguments["plan_id"],
                CompanyActivationPlan.tenant_id == get_current_tenant_id(),
            )
        )
    ).scalar_one_or_none()
    if not plan:
        raise ToolExecutionError(f"Plan {arguments['plan_id']} not found")

    return {
        "plan_id": str(plan.id),
        "organization_id": str(getattr(plan, "organization_id", "") or ""),
        "name": getattr(plan, "name", None),
        "status": getattr(plan, "status", None),
        "industry": getattr(plan, "industry", None),
        "phases": getattr(plan, "phases", None),
        "current_phase": getattr(plan, "current_phase", None),
        "progress_percent": getattr(plan, "progress_percent", None),
        "created_at": str(getattr(plan, "created_at", "")),
        "updated_at": str(getattr(plan, "updated_at", "")),
    }


async def _handle_list_industry_packs(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """List the 41 available industry packs. Each pack bundles
    compliance, workflows, agents, integrations, KPIs, ROI calc for
    a vertical. Used by automate_company to customize the activation
    plan."""
    _ensure_business_sys_path()
    try:
        # First call reads the loader module off disk and parses ~41 pack
        # JSONs; keep that off the event loop.
        def _build_loader():
            return _load_industry_pack_loader().get_industry_pack_loader()

        loader = await asyncio.to_thread(_build_loader)
    except Exception as e:
        return {
            "packs": [],
            "available": False,
            "message": failure_message(logger, "load the industry packs", e),
        }

    industries = loader.list_industries()
    return {
        "packs": industries,
        "count": len(industries) if hasattr(industries, "__len__") else 0,
    }


async def _handle_detect_industry(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Detect the best-fit industry pack for arbitrary text.

    Uses the same loader the orchestrator uses — keyword + alias match.
    Returns None if no pack matches (caller can fall through to a
    generic template)."""
    _ensure_business_sys_path()
    try:
        # First call reads the loader module off disk and parses ~41 pack
        # JSONs; keep that off the event loop.
        def _build_loader():
            return _load_industry_pack_loader().get_industry_pack_loader()

        loader = await asyncio.to_thread(_build_loader)
    except Exception as e:
        return {
            "industry": None,
            "available": False,
            "message": failure_message(logger, "load the industry packs", e),
        }

    industry_id = loader.detect_industry(arguments["text"])
    return {
        "industry": industry_id,
        "text_length": len(arguments["text"]),
        "matched": industry_id is not None,
    }


# ---- Quality Verification ----


async def _handle_verify_quality(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "content")
    from mcp_server.services.quality import MCPQualityService

    # assess_quality's `criteria` is a {dimension: {weight, threshold}} map
    # (accuracy / completeness / relevance / clarity). Passing `standards`
    # there — as the old fallback did — made every call return an error
    # payload. Use the default dimensions and echo the request honestly.
    result = await MCPQualityService(db).assess_quality(
        content=arguments["content"],
        content_type=arguments.get("content_type", "text"),
    )
    if arguments.get("standards"):
        result["requested_standards"] = list(arguments["standards"])
        result["note"] = (
            "Standards are recorded but not applied; the assessment scores the "
            "default quality dimensions (accuracy, completeness, relevance, clarity)."
        )
    return result

# ---------------------------------------------------------------------------
# Wave 5 handlers — Institute (education-led GTM, v11.1)
# ---------------------------------------------------------------------------
#
# The Institute platform service is under development. Tools return
# feature_pending in a structured shape so Claude can surface the status
# accurately — v11.3's claim-validation rule: never claim a feature is
# live if the backing code isn't shipped. Once InstituteService lands,
# these handlers can delegate to it with minimal change.


_INSTITUTE_PENDING_MESSAGE = (
    "AICtrlNet Institute platform is under development. This MCP tool "
    "is live but the backing service has not shipped yet. Track v11.1 "
    "education-led GTM milestone for availability."
)


def _institute_service(db):
    """Lazy-import helper. Returns None if the service module does not
    exist yet (pre-launch)."""
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.institute_service import (  # type: ignore
            InstituteService,
        )
    except Exception:
        return None
    return InstituteService(db)


async def _handle_list_institute_modules(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _institute_service(db)
    if svc is None:
        return {
            "status": "feature_pending",
            "message": _INSTITUTE_PENDING_MESSAGE,
            "available": False,
            "tier": arguments.get("tier"),
            "audience": arguments.get("audience"),
            "modules": [],
        }
    method = (
        getattr(svc, "list_modules", None)
        or getattr(svc, "get_modules", None)
    )
    if not method:
        return {"status": "feature_pending", "available": False, "modules": []}
    modules = await method(
        tier=arguments.get("tier"),
        audience=arguments.get("audience"),
    )
    return {
        "status": "available",
        "available": True,
        "modules": [
            (m.model_dump() if hasattr(m, "model_dump")
             else m.dict() if hasattr(m, "dict")
             else m)
            for m in modules
        ],
    }


async def _handle_enroll_in_module(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _institute_service(db)
    if svc is None:
        return {
            "status": "feature_pending",
            "message": _INSTITUTE_PENDING_MESSAGE,
            "available": False,
            "module_id": arguments["module_id"],
        }
    enroll = getattr(svc, "enroll", None) or getattr(svc, "enroll_user", None)
    if not enroll:
        return {"status": "feature_pending", "available": False}
    result = await enroll(user_id=user_id, module_id=arguments["module_id"])
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "dict"):
        return result.dict()
    return {"enrollment": result}


async def _handle_get_certification_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _institute_service(db)
    if svc is None:
        return {
            "status": "feature_pending",
            "message": _INSTITUTE_PENDING_MESSAGE,
            "available": False,
            "completed_modules": [],
            "in_progress_modules": [],
            "certifications": [],
        }
    method = (
        getattr(svc, "get_certifications", None)
        or getattr(svc, "get_certification_status", None)
    )
    if not method:
        return {"status": "feature_pending", "available": False}
    result = await method(user_id=user_id)
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "dict"):
        return result.dict()
    return {"certifications": result}


# ---------------------------------------------------------------------------
# Wave 6 handlers — Enterprise admin (analytics, audit, compliance, fleet,
# license, federated knowledge, cross-tenant). All handlers:
#
# 1. Add the enterprise src path to sys.path so their service imports work.
# 2. try/except ImportError → graceful degradation for non-Enterprise
#    deploys. (Enterprise-tier plan gate already prevents the handler
#    from being called on Community/Business deployments, but if a
#    Community deploy somehow routes here, we degrade rather than crash.)
# 3. Use get_current_tenant_id() to scope reads — no cross-tenant leak.
# ---------------------------------------------------------------------------


def _ensure_enterprise_sys_path() -> None:
    import sys

    for p in (
        "/workspace/editions/enterprise/src",
        "/workspace/editions/business/src",
        "/workspace/editions/community/src",
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


def _enterprise_pending(feature: str) -> Dict[str, Any]:
    return {
        "status": "feature_pending",
        "available": False,
        "feature": feature,
        "message": (
            "Enterprise service unavailable on this deploy. This MCP tool "
            "is plan-gated to Enterprise tier; the backing service ships "
            "with the Enterprise edition package."
        ),
    }


# ---- Analytics ----


# The tool's time_range and metric_type words, onto the analytics service's enums.
_ANALYTICS_TIME_RANGES = {
    "1h": "hour", "hour": "hour",
    "24h": "day", "1d": "day", "day": "day",
    "7d": "week", "week": "week",
    "30d": "month", "month": "month",
    "90d": "quarter", "quarter": "quarter",
    "365d": "year", "1y": "year", "year": "year",
}
# Resource usage and cost are not offered: nothing records them yet (schemas.analytics.NotMeasured).
_ANALYTICS_METRICS = {
    "task": "task_completion", "workflow": "workflow_execution", "agent": "agent_performance",
    "api": "api_calls", "error": "error_rate",
}


def _analytics_words(arguments: Dict[str, Any], default_window: str):
    """The analytics tools' metric and time range, normalized to the service's words; any other word is
    refused by name."""
    metric = str(arguments.get("metric_type") or "").strip().lower()
    metric = _ANALYTICS_METRICS.get(metric, metric)
    window = str(arguments.get("time_range") or default_window).strip().lower()
    if metric not in _ANALYTICS_METRICS.values():
        raise ToolExecutionError(
            f"Unknown metric_type {arguments.get('metric_type')!r}; use one of: "
            + ", ".join(sorted(_ANALYTICS_METRICS)))
    if window not in _ANALYTICS_TIME_RANGES:
        raise ToolExecutionError(
            f"Unknown time_range {arguments.get('time_range')!r}; use one of: 1h, 24h, 7d, 30d, 90d, 365d")
    return metric, _ANALYTICS_TIME_RANGES[window]


async def _handle_query_analytics(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str, caller: Any = None
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.analytics import AnalyticsService
        from schemas.analytics import AnalyticsQuery, AnalyticsTimeRange, MetricType
    except Exception:
        return _enterprise_pending("analytics")

    # The caller's own tenant, never one named in the arguments.
    tenant_id = getattr(caller, "tenant_id", None)
    if not tenant_id:
        raise ToolExecutionError("query_analytics needs a caller with a tenant")

    metric, window = _analytics_words(arguments, "7d")

    query = AnalyticsQuery(
        metric_type=MetricType(metric),
        time_range=AnalyticsTimeRange(window),
        filters=arguments.get("filters") or None,
        group_by=arguments.get("group_by") or None,
    )
    result = await AnalyticsService(db).query_analytics(query, tenant_id=tenant_id)
    return result.model_dump(mode="json")


async def _handle_get_dashboard_metrics(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.analytics import AnalyticsService
        from core.tenant_context import get_current_tenant_id
    except Exception:
        return _enterprise_pending("analytics")

    svc = AnalyticsService(db)
    tenant_id = get_current_tenant_id()
    result = await svc.get_dashboard_metrics(tenant_id=tenant_id)
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "dict"):
        return result.dict()
    return {"metrics": result}


async def _handle_get_metric_trends(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str, caller: Any = None
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.analytics import AnalyticsService
        from schemas.analytics import AnalyticsTimeRange, MetricType, NotMeasuredError
    except Exception:
        return _enterprise_pending("analytics")

    # The caller's own tenant, never the request context's or default-tenant.
    tenant_id = getattr(caller, "tenant_id", None)
    if not tenant_id:
        raise ToolExecutionError("get_metric_trends needs a caller with a tenant")
    metric, window = _analytics_words(arguments, "30d")
    try:
        trends = await AnalyticsService(db).get_trend_data(
            metric_type=MetricType(metric), time_range=AnalyticsTimeRange(window), tenant_id=tenant_id)
    except NotMeasuredError as e:
        return e.answer().model_dump(mode="json")
    return {"trends": [point.model_dump(mode="json") for point in trends]}


# ---- Audit ----


async def _handle_get_audit_logs(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from datetime import datetime

        from aictrlnet_enterprise.services.audit_service import AuditService
        from core.tenant_context import get_current_tenant_id
    except Exception:
        return _enterprise_pending("audit")

    tenant_id = get_current_tenant_id()

    def _parse(d):
        if not d:
            return None
        try:
            return datetime.fromisoformat(d.replace("Z", "+00:00"))
        except ValueError:
            return None

    result = await AuditService.get_audit_logs(
        db=db,
        resource_type=arguments.get("resource_type"),
        resource_id=arguments.get("resource_id"),
        action=arguments.get("action"),
        severity=arguments.get("severity"),
        success=arguments.get("success"),
        user_id=arguments.get("user_id"),
        start_date=_parse(arguments.get("start_date")),
        end_date=_parse(arguments.get("end_date")),
        limit=min(int(arguments.get("limit", 100)), 1000),
        offset=int(arguments.get("offset", 0)),
        order_by=arguments.get("order_by", "timestamp"),
        order_direction=arguments.get("order_direction", "desc"),
        tenant_id=tenant_id,
    )
    if isinstance(result, dict):
        return result
    if hasattr(result, "model_dump"):
        return result.model_dump()
    return {"logs": result if isinstance(result, list) else [result]}


async def _handle_get_audit_summary(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.audit_service import AuditService
        from core.tenant_context import get_current_tenant_id
    except Exception:
        return _enterprise_pending("audit")

    tenant_id = get_current_tenant_id()
    days = max(1, min(int(arguments.get("days", 7)), 90))
    result = await AuditService.get_audit_summary(
        db=db, tenant_id=tenant_id, days=days
    )
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "dict"):
        return result.dict()
    return {"summary": result}


# ---- Compliance ----


async def _handle_run_compliance_check(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.compliance import ComplianceService
        from schemas.compliance import ComplianceCheck
        from core.tenant_context import writer_tenant
    except Exception:
        return _enterprise_pending("compliance")

    svc = ComplianceService(db)
    tenant_id = writer_tenant(db)
    standards = arguments.get("standards") or ["SOC2"]
    scope = arguments.get("scope") or {}

    reports = []
    for standard_id in standards:
        check_request = ComplianceCheck(
            standard_id=standard_id,
            scope=scope,
        )
        report = await svc.run_compliance_check(
            check_request=check_request,
            tenant_id=tenant_id,
        )
        if hasattr(report, "model_dump"):
            reports.append(report.model_dump())
        elif hasattr(report, "dict"):
            reports.append(report.dict())
        else:
            reports.append({"result": str(report)})

    if len(reports) == 1:
        return reports[0]
    return {"reports": reports, "count": len(reports)}


async def _handle_list_compliance_standards(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.compliance import ComplianceService
    except Exception:
        return _enterprise_pending("compliance")

    svc = ComplianceService(db)
    standards = await svc.get_compliance_standards()
    return {
        "standards": [
            (s.model_dump() if hasattr(s, "model_dump")
             else s.dict() if hasattr(s, "dict")
             else s)
            for s in (standards if isinstance(standards, list) else [standards])
        ]
    }


async def _handle_get_enterprise_risk_assessment(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from core.tenant_context import get_current_tenant_id
        from aictrlnet_enterprise.services.ai_governance_enterprise import (  # type: ignore
            CrossTenantGovernanceService,
        )
    except ImportError:
        return _enterprise_pending("risk_assessment")

    tenant_id = get_current_tenant_id()
    summary = await CrossTenantGovernanceService(db).get_tenant_risk_stats(tenant_id)
    return {"tenant_id": tenant_id, "window_days": 30, "summary": summary}

# ---- Organizations + Tenants ----


async def _handle_list_organizations(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    _ensure_business_sys_path()
    try:
        from sqlalchemy import select

        from aictrlnet_business.models.organization import Organization  # type: ignore
        from aictrlnet_enterprise.models.enterprise import TenantUser  # type: ignore
        from core.tenant_context import get_current_tenant_id
    except ImportError:
        return _enterprise_pending("organizations")

    # Organization has no tenant column; scope through the tenant's members.
    members = select(TenantUser.user_id).where(TenantUser.tenant_id == get_current_tenant_id())
    rows = (
        await db.execute(
            select(Organization)
            .where(Organization.created_by.in_(members))
            .order_by(Organization.name)
            .limit(500)
        )
    ).scalars().all()
    return {
        "organizations": [
            {
                "id": str(o.id),
                "name": o.name,
                "type": o.type,
                "structure": o.structure,
                "created_by": o.created_by,
                "created_at": str(o.created_at),
            }
            for o in rows
        ],
        "count": len(rows),
    }

async def _handle_list_tenants(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    # Tenant is a Community model (aictrlnet_enterprise imports it from there —
    # see aictrlnet_enterprise/models/enterprise.py). There is no enterprise
    # override to prefer.
    from sqlalchemy import select

    from core.platform_shared_rows import real_tenants
    from models.tenant import Tenant

    # Filtered here, not left to forced RLS on `tenants`: a role that bypasses
    # RLS (the Studio's) or an admin session would otherwise list every tenant.
    principal = _principal(caller, user_id)
    query = select(Tenant).where(real_tenants(Tenant.id))
    if not principal.is_superuser:
        if not principal.tenant_id:
            raise ToolExecutionError("No tenant for this caller")
        query = query.where(Tenant.id == principal.tenant_id)
    query = (
        query
        .limit(min(int(arguments.get("limit", 100)), 500))
        .offset(int(arguments.get("offset", 0)))
    )
    try:
        rows = (await db.execute(query)).scalars().all()
    except Exception as e:
        # Wave-6 contract: enterprise-tier tools return a dict, never raise.
        return {"tenants": [], "count": 0, "available": False,
                "error": failure_message(logger, "list tenants", e)}
    return {
        "tenants": [
            {
                "id": str(getattr(t, "id", "")),
                "name": getattr(t, "name", None),
                "edition": getattr(t, "edition", None),
                "created_at": str(getattr(t, "created_at", "")),
            }
            for t in rows
        ],
        "count": len(rows),
    }

# ---- Federated knowledge + Cross-tenant ----


async def _handle_federated_knowledge_query(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "query")
    from services.knowledge.knowledge_retrieval_service import KnowledgeRetrievalService

    try:
        results = await KnowledgeRetrievalService(db).find_relevant_knowledge(
            query=arguments["query"],
            context=None,
            limit=min(int(arguments.get("limit", 10)), 100),
        )
    except Exception as e:
        # Wave-6 contract: enterprise-tier tools return a dict, never raise —
        # knowledge retrieval depends on optional infrastructure.
        return {
            "results": [],
            "federated": False,
            "available": False,
            "error": failure_message(logger, "query federated knowledge", e),
        }
    return {
        "results": [
            (r.model_dump() if hasattr(r, "model_dump")
             else r.dict() if hasattr(r, "dict")
             else {"content": str(r)})
            for r in results
        ],
        "federated": False,
        "note": "Scoped to the caller's tenant; cross-tenant federation is not yet shipped.",
    }

async def _handle_get_cross_tenant_insights(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    # Each group's metrics hold every member tenant's governance data, read past row-level
    # security, so only the platform operator gets them, as on the REST route.
    if not _principal(caller, user_id).is_superuser:
        raise ToolExecutionError("Cross-tenant insights are for the platform operator only")
    _ensure_enterprise_sys_path()
    try:
        from sqlalchemy import select

        from aictrlnet_enterprise.models.enterprise import TenantGroup  # type: ignore
        from aictrlnet_enterprise.services.ai_governance_enterprise import (  # type: ignore
            CrossTenantGovernanceService,
        )
        from core.tenant_context import get_current_tenant_id
    except ImportError:
        return _enterprise_pending("cross_tenant")

    tenant_id = get_current_tenant_id()
    # tenant_ids is a JSON list (not JSONB) — filter in Python; groups are few.
    groups = [
        g for g in (await db.execute(select(TenantGroup).where(TenantGroup.is_active == True))).scalars().all()  # noqa: E712
        if tenant_id in (g.tenant_ids or [])
    ]
    svc = CrossTenantGovernanceService(db)
    return {
        "tenant_id": tenant_id,
        "time_range": "30d",   # the backing computes a fixed 30-day window
        "tenant_groups": [
            {"id": str(g.id), "name": g.name, "metrics": await svc.get_cross_tenant_metrics(str(g.id))}
            for g in groups
        ],
    }

# ---- Fleet Management ----


async def _handle_list_fleet_agents(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.fleet_service import FleetService  # type: ignore
    except Exception:
        return _enterprise_pending("fleet_management")

    from core.database import session_tenant

    svc = FleetService(db)
    result = await svc.list_fleet_runtimes(
        tenant_id=session_tenant(db),
        status=arguments.get("status"),
        limit=min(int(arguments.get("limit", 100)), 500),
        offset=int(arguments.get("offset", 0)),
    )
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "dict"):
        return result.dict()
    if isinstance(result, dict):
        return {
            "fleet_agents": result.get("runtimes", []),
            "count": result.get("total", 0),
        }
    if isinstance(result, list):
        return {"fleet_agents": result, "count": len(result)}
    return {"fleet_agents": result}


async def _handle_get_fleet_autonomy_summary(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.fleet_service import FleetService  # type: ignore
    except Exception:
        return _enterprise_pending("fleet_management")

    svc = FleetService(db)
    result = await svc.get_fleet_summary()
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if hasattr(result, "dict"):
        return result.dict()
    return result if isinstance(result, dict) else {"summary": result}


# ---- License Management ----


_LICENSE_PENDING_MESSAGE = (
    "License management has no backing service yet in any edition. This MCP "
    "tool is registered and plan-gated to Enterprise, but returns "
    "feature_pending until the service ships. Tracked in the features doc, "
    "Appendix C."
)


async def _handle_get_license_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {
        "status": "feature_pending",
        "available": False,
        "feature": "license_management",
        "message": _LICENSE_PENDING_MESSAGE,
    }


async def _handle_list_license_entitlements(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {
        "status": "feature_pending",
        "available": False,
        "feature": "license_management",
        "entitlements": [],
        "count": 0,
        "message": _LICENSE_PENDING_MESSAGE,
    }

# ---------------------------------------------------------------------------
# Wave 7 B1.1 — MCP Client (federate external MCP servers)
# ---------------------------------------------------------------------------

# Stdio MCP servers are launched as local subprocesses from the stored `command`
# + `args`. An attacker who can register a server could otherwise set
# command="/bin/sh" args=["-c", "..."] and get RCE the moment the server is
# probed. Restrict the launcher to the known MCP-server bootstrappers, forbid
# inline-eval flags, and reject shell metacharacters.
_STDIO_ALLOWED_COMMANDS = {
    "npx", "node", "python", "python3", "uv", "uvx", "deno", "bun", "docker",
}
_STDIO_INLINE_EVAL_FLAGS = {"-c", "-e", "--eval", "--command"}
_STDIO_SHELL_METACHARS = set(";|&`$><\n\r")


def _validate_stdio_command(command, args) -> None:
    """Validate a stdio MCP launcher command/args, or raise ToolExecutionError."""
    import os as _os

    if not command or not isinstance(command, str):
        raise ToolExecutionError("stdio transport requires a 'command'")
    base = _os.path.basename(command.strip()).lower()
    # Strip a trailing extension (e.g. python3.11 -> python3.11 stays; node.exe -> node)
    if base.endswith(".exe"):
        base = base[:-4]
    if base not in _STDIO_ALLOWED_COMMANDS:
        raise ToolExecutionError(
            f"stdio command '{command}' is not permitted. Allowed launchers: "
            + ", ".join(sorted(_STDIO_ALLOWED_COMMANDS))
        )
    arg_list = args or []
    if not isinstance(arg_list, (list, tuple)):
        raise ToolExecutionError("stdio 'args' must be a list")
    for a in arg_list:
        s = str(a)
        if any(ch in _STDIO_SHELL_METACHARS for ch in s):
            raise ToolExecutionError("stdio args must not contain shell metacharacters")
        if s.strip().lower() in _STDIO_INLINE_EVAL_FLAGS:
            raise ToolExecutionError(
                "inline-eval flags (-c/-e) are not permitted for stdio MCP commands"
            )
    if any(ch in _STDIO_SHELL_METACHARS for ch in command):
        raise ToolExecutionError("stdio command must not contain shell metacharacters")


# The MCP server tools authorize per row, so they receive the principal.
_CALLER_AWARE_TOOLS = frozenset({
    "register_mcp_server",
    "discover_mcp_server_tools",
    "invoke_external_mcp_tool",
    "list_registered_mcp_servers",
    "unregister_mcp_server",
    "set_workflow_autonomy",
    "set_agent_autonomy",
    "configure_agent_identity",
    "register_federated_peer",
    "list_federated_peers",
    "discover_federated_capabilities",
    "get_cross_tenant_insights",
    "list_tenants",
    "query_analytics",
    "get_metric_trends",
})


# Rows registered through this surface belong to the caller. Sentinel ids the
# transport substitutes when it cannot resolve a user own nothing, so they can
# never become a bucket every such caller shares.
_SENTINEL_CALLER_IDS = {"unknown", "anonymous", "none", ""}


def _caller_owner_id(user_id) -> Optional[str]:
    uid = str(user_id).strip() if user_id is not None else ""
    return None if uid.lower() in _SENTINEL_CALLER_IDS else uid


def _mcp_config_for_row(row, config_cls, transport_cls):
    """Build a client config from an mcp_servers row.

    Three mismatches made this raise before it could connect: the config has no
    `api_key` field (the key travels as an Authorization header, as
    adapters/mcp/server_adapter.py sends it), the tool's transport vocabulary is
    http/sse while the client's enum is stdio/http_sse, and `command` is a
    required field that http rows do not have.
    """
    transport = str(row[3] or "http").lower()
    transport = transport_cls.STDIO if transport == "stdio" else transport_cls.HTTP_SSE
    api_key = row[6]
    return config_cls(
        name=str(row[0]),
        transport=transport,
        url=row[2],
        command=row[4] or "",
        args=(row[5] or "").split(",") if row[5] else [],
        headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
    )


def _principal(caller, user_id) -> "MCPCaller":
    """The principal to authorize with; absent one, a plain owner (fail closed)."""
    return caller or MCPCaller(user_id=_caller_owner_id(user_id))


def _assert_mcp_row_usable(row, caller: "MCPCaller") -> None:
    """Refuse a row the caller may not use exactly as an unknown id is refused."""
    owner = row[7] if len(row) > 7 else None
    if can_use(str(owner) if owner is not None else None, caller):
        return
    raise ToolExecutionError(f"MCP server {row[0]} not registered")


async def _handle_register_mcp_server(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    """Persist an external MCP server config to ``mcp_servers`` table."""
    import time
    import uuid

    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError

    from core.tenant_context import writer_tenant

    principal = _principal(caller, user_id)
    server_id = str(uuid.uuid4())
    # The caller's own tenant, not the request's: an OAuth client resolves the
    # request tenant to the client's tenant (mcp-dcr-public for DCR clients),
    # which is a bucket shared by every such client.
    tenant = principal.tenant_id or writer_tenant(db)
    transport = arguments.get("transport", "http")
    now = time.time()

    # This surface is driven by MCP clients and API keys, so it never registers
    # a server that would run a command on the platform host: an instruction
    # reaching a model would otherwise become host execution. Administrators
    # register stdio servers through the MCP server API, which knows the caller.
    if str(transport).lower() == "stdio":
        raise ToolExecutionError(
            "stdio MCP servers cannot be registered through this tool; an "
            "administrator registers them with POST /api/v1/mcp/servers"
        )

    url = (arguments.get("url") or "").strip()
    if not url:
        raise ToolExecutionError(
            f"register_mcp_server requires a url for '{transport}' transport"
        )
    # Checked when stored, as the MCP server API does; the client checks it again at send.
    from core.ssrf import SSRFError, validate_outbound_url

    try:
        validate_outbound_url(url)
    except SSRFError as e:
        raise ToolExecutionError(
            "MCP server url not allowed: " + failure_message(logger, "pass the outbound url check", e,
                                                             logging.WARNING)) from None

    try:
        await db.execute(
            text(
                """
                INSERT INTO mcp_servers
                  (id, name, url, api_key, service_type, status,
                   last_checked, created_at, updated_at,
                   transport_type, command, args, owner_user_id, tenant_id)
                VALUES (:id, :name, :url, :api_key, 'external', 'pending',
                        :now, :now, :now, :transport, :command, :args,
                        :owner, :tenant)
                """
            ),
            {
                "id": server_id,
                "name": arguments["name"],
                "url": url,
                "api_key": arguments.get("api_key"),
                "now": now,
                # Stored as the REST API's transport enum (stdio | http_sse): MCPServerResponse
                # validates it, so "http"/"sse" rows broke GET /mcp/servers.
                "transport": "http_sse",
                "command": arguments.get("command"),
                "args": ",".join(arguments.get("args") or []) or None,
                "owner": principal.user_id,
                "tenant": tenant,
            },
        )
        await db.commit()
    except IntegrityError as e:
        # The driver text names the constraint and the conflicting value, which
        # answers "is this URL already registered?" for rows the caller cannot
        # see. Say only that it could not be registered.
        await db.rollback()
        raise ToolExecutionError(
            "register_mcp_server failed: this server could not be registered"
        ) from e
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "register the MCP server", e)) from None

    return {
        "server_id": server_id,
        "name": arguments["name"],
        "transport": transport,
        "status": "pending",
        "message": "Server registered. Call discover_mcp_server_tools to verify connectivity.",
    }


async def _handle_discover_mcp_server_tools(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    """Connect to a registered external MCP server and enumerate its tools."""
    from sqlalchemy import text

    row = (
        await db.execute(
            text(
                "SELECT id, name, url, transport_type, command, args, api_key, "
                "owner_user_id FROM mcp_servers WHERE id = :id"
            ),
            {"id": arguments["server_id"]},
        )
    ).first()
    if row is None:
        raise ToolExecutionError(f"MCP server {arguments['server_id']} not registered")
    _assert_mcp_row_usable(row, _principal(caller, user_id))

    try:
        from adapters.implementations.ai.mcp_client_adapter import (
            MCPConnection,
            MCPServerConfig,
            MCPTransportType,
        )
    except Exception as e:
        return {"status": "feature_pending", "available": False,
                "message": failure_message(logger, "load the MCP client", e)}

    # Same rule at connect time, for rows that predate it: this surface does not
    # start host processes.
    if str(row[3]).lower() == "stdio":
        raise ToolExecutionError(
            "stdio MCP servers cannot be used through this tool; an "
            "administrator manages them through the MCP server API"
        )

    config = _mcp_config_for_row(row, MCPServerConfig, MCPTransportType)
    conn = MCPConnection(config)
    try:
        ok = await conn.connect()
        if not ok:
            return {"status": "connect_failed", "server_id": arguments["server_id"]}
        tools_list = getattr(conn, "tools", {}) or {}
        return {
            "server_id": arguments["server_id"],
            "tools": [
                {
                    "name": getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else None),
                    "description": getattr(t, "description", None) or (t.get("description") if isinstance(t, dict) else None),
                }
                for t in (tools_list.values() if isinstance(tools_list, dict) else tools_list)
            ],
            "count": len(tools_list),
        }
    finally:
        disconnect = getattr(conn, "disconnect", None)
        if callable(disconnect):
            try:
                await disconnect()
            except Exception:
                pass


async def _handle_invoke_external_mcp_tool(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    """Call a tool on a registered external MCP server."""
    from sqlalchemy import text

    row = (
        await db.execute(
            text(
                "SELECT id, name, url, transport_type, command, args, api_key, "
                "owner_user_id FROM mcp_servers WHERE id = :id"
            ),
            {"id": arguments["server_id"]},
        )
    ).first()
    if row is None:
        raise ToolExecutionError(f"MCP server {arguments['server_id']} not registered")
    _assert_mcp_row_usable(row, _principal(caller, user_id))

    try:
        from adapters.implementations.ai.mcp_client_adapter import (
            MCPConnection,
            MCPServerConfig,
            MCPTransportType,
        )
    except Exception as e:
        return {"status": "feature_pending", "available": False,
                "message": failure_message(logger, "load the MCP client", e)}

    # Same rule at connect time, for rows that predate it: this surface does not
    # start host processes.
    if str(row[3]).lower() == "stdio":
        raise ToolExecutionError(
            "stdio MCP servers cannot be used through this tool; an "
            "administrator manages them through the MCP server API"
        )

    config = _mcp_config_for_row(row, MCPServerConfig, MCPTransportType)
    conn = MCPConnection(config)
    try:
        if not await conn.connect():
            raise ToolExecutionError("Connection to external MCP server failed")
        try:
            result = await conn.call_tool(
                arguments["tool_name"], arguments.get("arguments") or {}
            )
        except Exception as e:
            raise ToolExecutionError(failure_message(logger, "call the external MCP tool", e)) from None
        return {
            "server_id": arguments["server_id"],
            "tool_name": arguments["tool_name"],
            "result": result,
        }
    finally:
        disconnect = getattr(conn, "disconnect", None)
        if callable(disconnect):
            try:
                await disconnect()
            except Exception:
                pass


async def _handle_list_registered_mcp_servers(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    from sqlalchemy import text

    principal = _principal(caller, user_id)
    if principal.is_superuser:
        rows = (
            await db.execute(
                text(
                    "SELECT id, name, transport_type, url, status, last_checked, owner_user_id "
                    "FROM mcp_servers ORDER BY name"
                )
            )
        ).all()
    else:
        rows = (
            await db.execute(
                text(
                    "SELECT id, name, transport_type, url, status, last_checked, owner_user_id "
                    "FROM mcp_servers "
                    "WHERE owner_user_id IS NULL OR owner_user_id = :owner "
                    "ORDER BY name"
                ),
                {"owner": principal.user_id},
            )
        ).all()
    return {
        "servers": [
            {
                "id": r[0],
                "name": r[1],
                "transport": r[2],
                # As REST does: only a caller who may use the server sees how to reach it
                # (a url often carries a token or key).
                "url": r[3] if can_use(str(r[6]) if r[6] is not None else None, principal) else None,
                "status": r[4],
                "last_checked": r[5],
            }
            for r in rows
        ],
        "count": len(rows),
    }


async def _handle_unregister_mcp_server(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    from sqlalchemy import text

    row = (
        await db.execute(
            text(
                "SELECT id, name, url, transport_type, command, args, api_key, "
                "owner_user_id FROM mcp_servers WHERE id = :id"
            ),
            {"id": arguments["server_id"]},
        )
    ).first()
    if row is None:
        raise ToolExecutionError(f"MCP server {arguments['server_id']} not registered")
    _assert_mcp_row_usable(row, _principal(caller, user_id))

    try:
        await db.execute(
            text("DELETE FROM mcp_servers WHERE id = :id"),
            {"id": arguments["server_id"]},
        )
        await db.commit()
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "unregister the MCP server", e)) from None
    return {"server_id": arguments["server_id"], "unregistered": True}


# ---------------------------------------------------------------------------
# Wave 7 B1.2 — Credential Management: not offered
# ---------------------------------------------------------------------------
#
# Tenants call these tools, and the only store they reached was the deployment-wide
# one (core.services.credential_service: env, file or vault, one per deployment), so
# one tenant could have read or written another's secrets. The deployment-wide store
# is never reached from tenant-callable code (ruling, 3 Dec 2026). Until there is a
# per-tenant credential product, the six tools answer feature_pending with the reason;
# platform credentials are managed through Settings -> Integrations.

CREDENTIAL_TOOLS_NOT_OFFERED = (
    "no per-tenant credential product yet; the deployment-wide store is never exposed to tenants"
)


async def _credential_tool_not_offered(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {"status": "feature_pending", "available": False, "reason": CREDENTIAL_TOOLS_NOT_OFFERED}


_handle_create_credential = _credential_tool_not_offered
_handle_list_credentials = _credential_tool_not_offered
_handle_get_credential = _credential_tool_not_offered
_handle_delete_credential = _credential_tool_not_offered
_handle_rotate_credential = _credential_tool_not_offered
_handle_validate_credential = _credential_tool_not_offered


# ---------------------------------------------------------------------------
# Wave 7 B1.3 — Personal Agent Hub
# ---------------------------------------------------------------------------


def _personal_agent_service(db):
    try:
        from services.personal_agent_service import PersonalAgentService  # type: ignore
    except Exception:
        return None
    try:
        return PersonalAgentService(db)
    except Exception:
        return None


def _pa_dump(obj) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    if isinstance(obj, (dict, list, str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


async def _handle_get_personal_agent_config(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _personal_agent_service(db)
    if svc is None:
        return {"status": "feature_pending", "available": False}
    config = await svc.get_or_create_config(user_id)
    return {"config": _pa_dump(config)}


async def _handle_update_personal_agent_config(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _personal_agent_service(db)
    if svc is None:
        return {"status": "feature_pending", "available": False}
    from pydantic import ValidationError
    from schemas.personal_agent import PersonalAgentConfigUpdate

    fields = {k: arguments[k] for k in ("agent_name", "personality", "preferences", "status") if k in arguments}
    if not fields:
        raise ToolExecutionError("Nothing to update: pass agent_name, personality, preferences or status")
    try:
        updates = PersonalAgentConfigUpdate(**fields)
    except ValidationError as exc:
        raise ToolExecutionError(f"Invalid personal agent config: {exc.errors()[0]['msg']}") from exc
    config = await svc.update_config(user_id, updates)
    return {"config": _pa_dump(config), "updated": True}


async def _handle_get_personal_agent_activity(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _personal_agent_service(db)
    if svc is None:
        return {"activity": [], "available": False, "status": "feature_pending"}
    feed = getattr(svc, "get_activity_feed", None)
    if not feed:
        return {"activity": [], "available": False}
    result = await feed(user_id, limit=int(arguments.get("limit", 50)))
    return {"activity": _pa_dump(result)}


async def _handle_connect_external_agent(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Register an external agent runtime (BYOA) owned by the caller through
    the runtime gateway — the same registration as POST /runtime/register."""
    from core.tenant_context import writer_tenant

    _ensure_business_sys_path()
    try:  # Business+: the governed gateway, as POST /runtime/register uses
        from aictrlnet_business.schemas.runtime_gateway import RuntimeRegistrationRequest  # type: ignore
        from aictrlnet_business.services.runtime_governance_service import (  # type: ignore
            RuntimeGovernanceService as Service,
        )
    except ImportError:
        from schemas.runtime_gateway_basic import RuntimeRegistrationRequest
        from services.runtime_audit_service import RuntimeAuditService as Service

    tenant_id = writer_tenant(db)
    config = {k: arguments[k] for k in ("endpoint", "credentials_ref") if arguments.get(k)}
    registered = await Service(db).register_runtime(
        RuntimeRegistrationRequest(
            runtime_type=arguments["agent_type"],
            instance_name=arguments["agent_id"],
            config=config,
        ),
        {"id": user_id, "tenant_id": tenant_id},
    )
    return _pa_dump(registered)


async def _handle_create_personal_workflow(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _personal_agent_service(db)
    if svc is None:
        return {"status": "feature_pending", "available": False}
    add = getattr(svc, "add_workflow", None)
    if not add:
        return {"status": "feature_pending", "available": False}
    try:
        result = await add(user_id=user_id, workflow_id=arguments["workflow_id"])
    except InvalidRequest as e:
        raise ToolExecutionError(str(e)) from e
    except ValueError as e:
        raise ToolExecutionError(failure_message(logger, "add the workflow", e)) from None
    return {
        "workflow_id": arguments["workflow_id"],
        "result": _pa_dump(result),
    }


async def _handle_promote_personal_workflow(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Feature_pending — org-promotion service not yet shipped."""
    return {
        "status": "feature_pending",
        "available": False,
        "message": (
            "Personal-to-org workflow promotion service not yet factored "
            "out. Tracked under Wave 7 B1.3 follow-up."
        ),
        "workflow_id": arguments["workflow_id"],
    }


# ---------------------------------------------------------------------------
# Wave 7 B1.4 — Marketplace (publish / compose / sync — feature_pending)
# ---------------------------------------------------------------------------


def _marketplace_service(db):
    try:
        from services.marketplace_service import MarketplaceService  # type: ignore
    except Exception:
        return None
    try:
        return MarketplaceService(db)
    except Exception:
        return None


async def _handle_list_org_marketplace_items(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _marketplace_service(db)
    if svc is None:
        return {"items": [], "available": False, "status": "feature_pending"}
    browse = getattr(svc, "browse", None)
    if not browse:
        return {"items": [], "available": False}
    result = await browse(
        category=arguments.get("category"),
        limit=int(arguments.get("limit", 50)),
        offset=int(arguments.get("offset", 0)),
    )
    return {"items": _pa_dump(result)}


async def _handle_publish_to_org_marketplace(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _marketplace_service(db)
    publish = getattr(svc, "publish", None) if svc else None
    if publish is None:
        return {
            "status": "feature_pending",
            "available": False,
            "message": (
                "MarketplaceService.publish not yet implemented "
                "(Feature #19 P4 Planned)."
            ),
            "item_id": arguments.get("item_id"),
        }
    result = await publish(
        user_id=user_id,
        item_type=arguments["item_type"],
        item_id=arguments["item_id"],
        title=arguments.get("title"),
        description=arguments.get("description"),
        visibility=arguments.get("visibility", "org"),
    )
    return {"published": True, "result": _pa_dump(result)}


async def _handle_compose_marketplace_items(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _marketplace_service(db)
    compose = getattr(svc, "compose", None) if svc else None
    if compose is None:
        return {
            "status": "feature_pending",
            "available": False,
            "message": "Composition engine not yet shipped.",
            "item_ids": arguments["item_ids"],
        }
    result = await compose(
        user_id=user_id,
        item_ids=arguments["item_ids"],
        name=arguments["name"],
        description=arguments.get("description"),
    )
    return {"composed": True, "result": _pa_dump(result)}


async def _handle_sync_public_marketplace_updates(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _marketplace_service(db)
    sync = getattr(svc, "sync_public_updates", None) if svc else None
    if sync is None:
        return {
            "status": "feature_pending",
            "available": False,
            "message": "Public registry sync not yet shipped.",
        }
    result = await sync(user_id=user_id)
    return {"synced": True, "result": _pa_dump(result)}


# ---------------------------------------------------------------------------
# Wave 7 B1.5 — External platform native execution
# ---------------------------------------------------------------------------


async def _execute_platform(
    platform: str,
    db: AsyncSession,
    user_id: str,
    credential_id: str,
    target_id: str,
    input_data: Optional[Dict[str, Any]] = None,
    id_field: str = "workflow_id",
    tool: str = "",
) -> Dict[str, Any]:
    """Run ``target_id`` on an automation platform with the caller's stored credential.

    The same path as the REST execute endpoint and the platform workflow node: the
    credential is the caller's row in platform_credentials (tenant-scoped by RLS),
    the adapter comes from the platform registry, and the call is recorded in
    platform_executions.
    """
    import uuid
    from datetime import datetime

    from models.platform_integration import PlatformExecution
    # The adapters register under the schemas enum; models.PlatformType never equals it.
    from schemas.platform_integration import PlatformType
    from services.platform_adapters import ExecutionRequest, PlatformAdapterService
    from services.platform_credential_service import PlatformCredentialService

    platform_type = PlatformType(platform)
    credentials = PlatformCredentialService(db)
    stored = None
    if str(credential_id).isdigit():
        stored = await credentials.get_credential(int(credential_id), user_id)
    if stored is None:
        raise ToolExecutionError(f"Credential {credential_id} not found for this user")
    stored_platform = getattr(stored.platform, "value", stored.platform)
    if stored_platform != platform:
        raise ToolExecutionError(
            f"Credential {credential_id} is a {stored_platform} credential, not {platform}")
    credential_data = await credentials.get_credential_data(int(credential_id), user_id)
    if not credential_data:
        raise ToolExecutionError(f"Credential {credential_id} has no stored secret")

    adapter = PlatformAdapterService(db).get_adapter_instance(platform_type)
    if adapter is None:
        raise ToolExecutionError(f"No adapter registered for {platform}")

    input_data = input_data or {}
    record = PlatformExecution(
        workflow_id=f"mcp:{tool or platform}",
        node_id=tool or platform,
        execution_id=f"mcp-{uuid.uuid4()}",
        platform=platform,
        external_workflow_id=target_id,
        credential_id=int(credential_id),
        input_data=input_data,
        status="running",
        started_at=datetime.utcnow(),
    )
    db.add(record)
    await db.commit()

    try:
        response = await adapter.execute_workflow(
            credential_data, ExecutionRequest(workflow_id=target_id, input_data=input_data))
    except Exception as e:
        record.status = "failed"
        record.error_data = {"error": str(e)}
        record.completed_at = datetime.utcnow()
        await db.commit()
        raise ToolExecutionError(failure_message(logger, "run the platform workflow", e)) from None

    status = getattr(response.status, "value", response.status)
    record.external_execution_id = response.execution_id
    record.status = status
    record.output_data = response.output_data
    record.error_data = {"error": response.error} if response.error else None
    record.completed_at = response.completed_at or datetime.utcnow()
    record.duration_ms = response.duration_ms
    record.estimated_cost = response.cost_estimate or 0
    result = {
        id_field: target_id,
        "execution_id": response.execution_id,
        "status": status,
        "output_data": response.output_data,
        "error": response.error,
    }
    # The platform has run it: failing to record that is a warning, never a failed tool,
    # which would invite running it on the platform again.
    try:
        await db.commit()
    except Exception as e:
        logger.error(f"{platform} run {response.execution_id} of {target_id} happened, but recording it failed: {e}")
        try:
            await db.rollback()
        except Exception:
            pass
        result["warning"] = (
            f"The run happened on {platform} (execution {response.execution_id}), but recording it "
            "here failed; it won't appear in this platform's execution history.")
    return result


async def _handle_execute_n8n_workflow(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return await _execute_platform(
        "n8n", db, user_id,
        arguments["credential_id"], arguments["workflow_id"],
        arguments.get("input_data"), id_field="workflow_id", tool="execute_n8n_workflow",
    )


async def _handle_execute_zapier_zap(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return await _execute_platform(
        "zapier", db, user_id,
        arguments["credential_id"], arguments["zap_id"],
        arguments.get("input_data"), id_field="zap_id", tool="execute_zapier_zap",
    )


async def _handle_execute_make_scenario(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return await _execute_platform(
        "make", db, user_id,
        arguments["credential_id"], arguments["scenario_id"],
        arguments.get("input_data"), id_field="scenario_id", tool="execute_make_scenario",
    )


async def _handle_execute_power_automate_flow(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return await _execute_platform(
        "power_automate", db, user_id,
        arguments["credential_id"], arguments["flow_id"],
        arguments.get("input_data"), id_field="flow_id", tool="execute_power_automate_flow",
    )


# ---------------------------------------------------------------------------
# Wave 7 B1.6 — OpenClaw + A2A delegation (mostly feature_pending)
# ---------------------------------------------------------------------------


async def _handle_evaluate_runtime_action(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    # Try dedicated runtime_gateway_service first, then fall back to
    # agent_runtime_bridge, then feature_pending.
    for module_path, class_name in (
        ("aictrlnet_enterprise.services.runtime_gateway_service", "RuntimeGatewayService"),
        ("aictrlnet_business.services.agent_runtime_bridge", "AgentRuntimeBridge"),
    ):
        try:
            import importlib
            mod = importlib.import_module(module_path)
            Cls = getattr(mod, class_name, None)
            if Cls is None:
                continue
            svc = Cls(db) if "db" in Cls.__init__.__code__.co_varnames else Cls()
            method = (
                getattr(svc, "evaluate_action", None)
                or getattr(svc, "pre_action_evaluate", None)
                or getattr(svc, "evaluate_runtime_action", None)
            )
            if method:
                result = await method(
                    agent_id=arguments["agent_id"],
                    action=arguments["action"],
                    context=arguments.get("context") or {},
                )
                return {"result": _pa_dump(result)}
        except Exception:
            continue
    return {
        "status": "feature_pending",
        "available": False,
        "message": (
            "OpenClaw RuntimeGatewayService not yet factored out. "
            "Tools for runtime-action evaluation will light up when the "
            "service lands."
        ),
    }


async def _handle_get_delegation_chain(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    for module_path, class_name in (
        ("aictrlnet_enterprise.services.runtime_gateway_service", "RuntimeGatewayService"),
        ("aictrlnet_business.services.agent_runtime_bridge", "AgentRuntimeBridge"),
    ):
        try:
            import importlib
            mod = importlib.import_module(module_path)
            Cls = getattr(mod, class_name, None)
            if Cls is None:
                continue
            svc = Cls(db) if "db" in Cls.__init__.__code__.co_varnames else Cls()
            method = (
                getattr(svc, "get_delegation_chain", None)
                or getattr(svc, "get_chain", None)
            )
            if method:
                result = await method(invocation_id=arguments["invocation_id"])
                return {"chain": _pa_dump(result)}
        except Exception:
            continue
    return {
        "status": "feature_pending",
        "available": False,
        "chain": None,
    }


async def _handle_list_a2a_agents(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.google_a2a import GoogleA2AService  # type: ignore
    except ImportError:
        return {"agents": [], "available": False, "status": "feature_pending"}

    rows = await GoogleA2AService(db).list_agents(
        capabilities=arguments.get("capabilities"),
        limit=100,
        offset=0,
    )
    return {
        "agents": [
            {
                "id": str(a.id),
                "name": a.name,
                "url": a.url,
                "description": a.description,
                "capabilities": list(a.capabilities or []),
                "status": a.status,
                "health_status": a.health_status,
                "version": a.version,
            }
            for a in rows
        ],
        "count": len(rows),
    }


async def _handle_register_runtime_webhook(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {
        "status": "feature_pending",
        "available": False,
        "message": "Runtime webhook registration pending RuntimeGatewayService.",
        "name": arguments.get("name"),
    }


async def _handle_list_runtime_webhooks(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {"webhooks": [], "available": False, "status": "feature_pending"}


# ---------------------------------------------------------------------------
# Wave 7 B1.7 — Pods + Swarm Intelligence
# ---------------------------------------------------------------------------


def _swarm_service(db):
    _ensure_business_sys_path()
    for path in (
        "aictrlnet_business.services.swarm_intelligence_service",
        "aictrlnet_business.services.pod_service",
    ):
        try:
            import importlib
            mod = importlib.import_module(path)
            for cls_name in ("SwarmIntelligenceService", "PodService"):
                Cls = getattr(mod, cls_name, None)
                if Cls:
                    try:
                        return Cls(db)
                    except TypeError:
                        return Cls()
        except Exception:
            continue
    return None


async def _handle_form_pod(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _swarm_service(db)
    if not svc:
        return {"status": "feature_pending", "available": False}
    method = getattr(svc, "form_pod", None) or getattr(svc, "create_pod", None)
    if not method:
        return {"status": "feature_pending", "available": False}
    result = await method(
        name=arguments.get("name"),
        agent_ids=arguments["agent_ids"],
        objective=arguments["objective"],
        collaboration_contract=arguments.get("collaboration_contract"),
        user_id=user_id,
    )
    pod = _pa_dump(result)
    # Business: the activation gate's answer (active, or pending_approval for a high-risk pod).
    formation = pod.pop("formation", None) if isinstance(pod, dict) else None
    return {"pod": pod, "formation": formation} if formation is not None else {"pod": pod}


async def _handle_list_pods(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _swarm_service(db)
    if not svc:
        return {"pods": [], "available": False, "status": "feature_pending"}
    method = getattr(svc, "list_pods", None)
    if not method:
        return {"pods": [], "available": False}
    result = await method(status=arguments.get("status"), limit=arguments.get("limit", 50))
    return {"pods": _pa_dump(result)}


async def _handle_get_pod_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _swarm_service(db)
    if not svc:
        return {"status": "feature_pending", "available": False}
    method = getattr(svc, "get_pod_status", None) or getattr(svc, "get_pod", None)
    if not method:
        return {"status": "feature_pending", "available": False}
    from aictrlnet_business.models.pod_swarm import AgentPod  # type: ignore

    await _require_tenant_row(db, AgentPod, arguments["pod_id"], "Pod")
    result = await method(pod_id=arguments["pod_id"])
    return {"pod": _pa_dump(result)}


async def _handle_dispatch_swarm(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    svc = _swarm_service(db)
    if not svc:
        return {"status": "feature_pending", "available": False}
    method = getattr(svc, "dispatch_swarm", None) or getattr(svc, "dispatch", None)
    if not method:
        return {"status": "feature_pending", "available": False}
    result = await method(
        agent_ids=arguments["agent_ids"],
        task=arguments["task"],
        aggregation_strategy=arguments.get("aggregation_strategy", "best_of_n"),
        user_id=user_id,
    )
    result = _pa_dump(result)
    if isinstance(result, dict) and result.get("status") == "pending_approval":
        return result  # the pod waits for a person's approval; the swarm has not run
    return {"swarm_result": result}


# ---------------------------------------------------------------------------
# Wave 7 B1.8 — Framework cascading + ML matching
# ---------------------------------------------------------------------------


async def _handle_get_framework_cascade(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    # Static default cascade per features doc; tenant override would
    # be read from an LLMRegistry config row if that's shipped.
    return {
        "priority": [
            "langchain",
            "autogpt",
            "crewai",
            "autogen",
            "semantic_kernel",
        ],
        "source": "default",
        "note": (
            "Default cascade per features doc §AI Framework Cascading. "
            "Tenant-level override via set_framework_priority is "
            "feature_pending until LLMRegistry stores per-tenant priority."
        ),
    }


async def _handle_set_framework_priority(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {
        "status": "feature_pending",
        "available": False,
        "message": (
            "Tenant-level framework priority override not yet shipped. "
            "Edit framework order via server env vars for now."
        ),
        "priority": arguments["priority"],
    }


async def _handle_get_execution_framework_trace(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from models.workflow_execution import WorkflowExecution

    _require(arguments, "execution_id")
    await _require_tenant_row(db, WorkflowExecution, arguments["execution_id"], "Execution")
    # Look up execution record; frameworks-used would be in metadata
    try:
        from sqlalchemy import text
        row = (
            await db.execute(
                text(
                    "SELECT id, metadata FROM workflow_executions "
                    "WHERE id = :id LIMIT 1"
                ),
                {"id": arguments["execution_id"]},
            )
        ).first()
        if row:
            meta = row[1] if isinstance(row[1], dict) else (
                __import__("json").loads(row[1]) if isinstance(row[1], str) else {}
            )
            return {
                "execution_id": arguments["execution_id"],
                "framework_used": meta.get("framework_used") if isinstance(meta, dict) else None,
                "cascade_attempts": meta.get("cascade_attempts", []) if isinstance(meta, dict) else [],
            }
    except Exception:
        pass
    return {
        "execution_id": arguments["execution_id"],
        "framework_used": None,
        "cascade_attempts": [],
        "status": "feature_pending",
    }


async def _handle_match_agents_to_task(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Rank agents against a free-text task.

    Backed by IntelligentAgentSelector — the same multi-factor scorer the
    workflow enhancer, agent resolver and progressive executor use (capabilities
    0.5 / performance 0.2 / specialization 0.2 / availability 0.1, with an ML
    adjustment and an optional LLM re-rank).
    """
    _require(arguments, "task")
    task = arguments["task"]
    # inputSchema caps top_k at 10; clamp rather than trust the caller.
    top_k = max(1, min(int(arguments.get("top_k", 3)), 10))

    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.intelligent_agent_selector import (  # type: ignore
            AgentRequirements,
            ExecutionContext,
            IntelligentAgentSelector,
        )
        from aictrlnet_business.services.unified_agent_resolver import (  # type: ignore
            UnifiedAgentResolver,
        )
    except ImportError:
        return {
            "matches": [],
            "available": False,
            "status": "feature_pending",
            "message": "Agent matching requires the Business edition.",
        }

    # The extractor is a narrow regex/keyword matcher (10 generic patterns plus
    # four keywords) — it returns [] for most real task text. So:
    #   * required_capabilities stays EMPTY, because a non-empty required list
    #     makes _get_candidate_agents drop any agent without a >=50% overlap
    #     (_has_basic_capabilities), and a ranking tool must rank, not pre-filter.
    #   * whatever we can extract — or the raw task as a fallback — goes to
    #     preferred_capabilities, which is what _calculate_capability_score feeds
    #     to _match_capabilities_semantic (ML service, semantic_similarity).
    capabilities = UnifiedAgentResolver().extract_capabilities(task)

    selector = IntelligentAgentSelector(db)
    try:
        await selector.initialize()
    except Exception as e:
        # ML Service is optional — capability matching falls back to keywords.
        logger.warning(f"ML Service unavailable for agent matching: {e}")

    ranked = await selector.rank_agents(
        requirements=AgentRequirements(
            required_capabilities=[],
            preferred_capabilities=capabilities or [task],
        ),
        context=ExecutionContext(
            allow_agent_creation=False,
            allow_degraded_mode=False,
            user_id=user_id,
        ),
        user_request=task,
        top_k=top_k,
    )

    return {
        "task": task,
        "derived_capabilities": capabilities,
        "matches": [
            {
                "id": str(getattr(agent, "id", "")),
                "name": getattr(agent, "name", None),
                "agent_type": getattr(agent, "agent_type", None),
                "department": getattr(agent, "department", None),
                "confidence": round(float(score), 4),
            }
            for agent, score in ranked
            if agent is not None
        ],
    }


# ---------------------------------------------------------------------------
# Wave 7 B1.9 — Activity Timeline + Operations Status
# ---------------------------------------------------------------------------


async def _handle_get_activity_timeline(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """Aggregate recent events across workflows / executions / approvals
    / audit. Simple union of the last N entries across those tables."""
    from datetime import datetime

    from sqlalchemy import text

    from core.tenant_context import get_current_tenant_id

    tenant_id = get_current_tenant_id()
    limit = min(int(arguments.get("limit", 100)), 500)
    event_types = arguments.get("event_types") or [
        "workflow_execution",
        "approval_decision",
        "audit_log",
    ]
    since_s = arguments.get("since")
    events: list = []

    if "workflow_execution" in event_types:
        try:
            rows = (
                await db.execute(
                    text(
                        "SELECT id, workflow_id, status, started_at "
                        "FROM workflow_executions "
                        "WHERE tenant_id = :t "
                        "ORDER BY started_at DESC LIMIT :l"
                    ),
                    {"t": tenant_id, "l": limit},
                )
            ).all()
            for r in rows:
                events.append({
                    "type": "workflow_execution",
                    "id": str(r[0]),
                    "workflow_id": str(r[1]) if r[1] else None,
                    "status": r[2],
                    "at": str(r[3]) if r[3] else None,
                })
        except Exception:
            pass

    # Sort combined events by timestamp (best-effort; strings OK since
    # ISO-8601 sorts correctly)
    events.sort(key=lambda e: e.get("at") or "", reverse=True)
    return {
        "events": events[:limit],
        "count": len(events[:limit]),
        "tenant_id": tenant_id,
    }


async def _handle_get_operations_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text

    from core.tenant_context import get_current_tenant_id

    tenant_id = get_current_tenant_id()
    counts = {}
    for label, sql in (
        ("workflows_active", "SELECT COUNT(*) FROM workflow_executions WHERE tenant_id = :t AND status IN ('running','pending')"),
        ("pods_active", "SELECT COUNT(*) FROM mcp_pods WHERE tenant_id = :t AND status = 'active'"),
        ("approvals_pending", "SELECT COUNT(*) FROM approval_requests WHERE tenant_id = :t AND status = 'PENDING'"),
    ):
        try:
            row = (await db.execute(text(sql), {"t": tenant_id})).first()
            counts[label] = int(row[0]) if row else 0
        except Exception:
            counts[label] = None
    return {"tenant_id": tenant_id, "counts": counts}


# ---------------------------------------------------------------------------
# Wave 7 Track B2 handlers (compact — direct SQL against Track C tables)
# ---------------------------------------------------------------------------


# ---- B2.1 Cost ----

async def _handle_get_cost_analytics(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.mcp_cost_service import MCPCostService  # type: ignore
        svc = MCPCostService(db)
        method = getattr(svc, "get_cost_analytics", None) or getattr(svc, "get_analytics", None)
        if method:
            return {"analytics": _pa_dump(await method(
                period=arguments.get("period", "month"),
                breakdown_by=arguments.get("breakdown_by"),
            ))}
    except Exception:
        pass
    return {"status": "feature_pending", "available": False}


async def _handle_get_platform_cost_estimate(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    try:
        from services.platform_cost_optimizer import PlatformCostOptimizer  # type: ignore
        opt = PlatformCostOptimizer(db) if "db" in PlatformCostOptimizer.__init__.__code__.co_varnames else PlatformCostOptimizer()
        method = getattr(opt, "estimate_cost", None) or getattr(opt, "get_estimate", None)
        if method:
            return {"estimates": _pa_dump(await method(
                workflow_id=arguments["workflow_id"],
                input_size=arguments.get("input_size"),
            ))}
    except Exception:
        pass
    return {"status": "feature_pending", "available": False, "workflow_id": arguments["workflow_id"]}


async def _handle_optimize_workflow_cost(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    try:
        from services.platform_cost_optimizer import PlatformCostOptimizer  # type: ignore
        opt = PlatformCostOptimizer(db) if "db" in PlatformCostOptimizer.__init__.__code__.co_varnames else PlatformCostOptimizer()
        method = getattr(opt, "suggest_optimizations", None) or getattr(opt, "optimize", None)
        if method:
            return {"suggestions": _pa_dump(await method(workflow_id=arguments["workflow_id"]))}
    except Exception:
        pass
    return {"status": "feature_pending", "available": False}


async def _handle_analyze_cost_trends(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.analytics import AnalyticsService  # type: ignore
        svc = AnalyticsService(db)
        method = getattr(svc, "analyze_cost_trends", None) or getattr(svc, "get_cost_trends", None)
        if method:
            return {"trends": _pa_dump(await method(days=arguments.get("days", 90)))}
    except Exception:
        pass
    return {"status": "feature_pending", "available": False}


# ---- B2.2 SLA (direct SQL against mcp_slas / mcp_sla_violations) ----

async def _handle_create_sla(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import uuid
    from sqlalchemy import text
    from core.tenant_context import writer_tenant

    sla_id = str(uuid.uuid4())
    tenant_id = writer_tenant(db)
    try:
        await db.execute(
            text(
                """
                INSERT INTO mcp_slas (id, tenant_id, name, description, resource_type,
                                      resource_id, metric, target_value, window_seconds,
                                      severity, enabled, created_by)
                VALUES (:id, :t, :name, :desc, :rt, :rid, :metric, :target, :window, :sev, true, :u)
                """
            ),
            {
                "id": sla_id, "t": tenant_id, "name": arguments["name"],
                "desc": arguments.get("description"),
                "rt": arguments["resource_type"], "rid": arguments.get("resource_id"),
                "metric": arguments["metric"], "target": arguments["target_value"],
                "window": arguments.get("window_seconds", 3600),
                "sev": arguments.get("severity", "medium"), "u": user_id,
            },
        )
        await db.commit()
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "create the SLA", e)) from None
    return {"sla_id": sla_id, "name": arguments["name"]}


async def _handle_list_slas(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    from core.tenant_context import get_current_tenant_id

    tenant_id = get_current_tenant_id()
    sql = "SELECT id, name, resource_type, metric, target_value, enabled FROM mcp_slas WHERE tenant_id = :t"
    if arguments.get("enabled_only", True):
        sql += " AND enabled = true"
    rows = (await db.execute(text(sql), {"t": tenant_id})).all()
    return {
        "slas": [
            {"id": r[0], "name": r[1], "resource_type": r[2], "metric": r[3],
             "target_value": r[4], "enabled": r[5]}
            for r in rows
        ],
        "count": len(rows),
    }


async def _handle_get_sla_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    from core.tenant_context import writer_tenant

    tenant_id = writer_tenant(db)
    row = (await db.execute(
        text("SELECT id, name, metric, target_value, window_seconds FROM mcp_slas WHERE id = :id AND tenant_id = :t"),
        {"id": arguments["sla_id"], "t": tenant_id},
    )).first()
    if not row:
        raise ToolExecutionError(f"SLA {arguments['sla_id']} not found")
    # Violations count
    viols = (await db.execute(
        text("SELECT COUNT(*) FROM mcp_sla_violations WHERE sla_id = :id AND tenant_id = :t AND resolved = false"),
        {"id": arguments["sla_id"], "t": tenant_id},
    )).first()
    return {
        "sla_id": row[0], "name": row[1], "metric": row[2],
        "target_value": row[3], "window_seconds": row[4],
        "unresolved_violations": int(viols[0]) if viols else 0,
    }


async def _handle_get_sla_violations(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    from core.tenant_context import get_current_tenant_id

    tenant_id = get_current_tenant_id()
    conds = ["tenant_id = :t"]
    params: Dict[str, Any] = {"t": tenant_id}
    if "resolved" in arguments:
        conds.append("resolved = :r")
        params["r"] = bool(arguments["resolved"])
    if arguments.get("severity"):
        conds.append("severity = :sev")
        params["sev"] = arguments["severity"]
    sql = f"SELECT id, sla_id, observed_value, target_value, severity, resolved, detected_at FROM mcp_sla_violations WHERE {' AND '.join(conds)} ORDER BY detected_at DESC LIMIT :l"
    params["l"] = min(int(arguments.get("limit", 100)), 1000)
    rows = (await db.execute(text(sql), params)).all()
    return {
        "violations": [
            {"id": r[0], "sla_id": r[1], "observed": r[2], "target": r[3],
             "severity": r[4], "resolved": r[5], "detected_at": str(r[6])}
            for r in rows
        ],
        "count": len(rows),
    }


async def _handle_get_sla_metrics(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    from core.tenant_context import get_current_tenant_id

    tenant_id = get_current_tenant_id()
    period = arguments.get("period", "month")
    interval_map = {"day": "1 day", "week": "7 days", "month": "30 days"}
    interval = interval_map.get(period, "30 days")
    try:
        total = (await db.execute(
            text("SELECT COUNT(*) FROM mcp_slas WHERE tenant_id = :t"),
            {"t": tenant_id},
        )).first()
        breaches = (await db.execute(
            text(f"SELECT COUNT(*) FROM mcp_sla_violations WHERE tenant_id = :t AND detected_at >= now() - interval '{interval}'"),
            {"t": tenant_id},
        )).first()
        return {
            "period": period,
            "total_slas": int(total[0]) if total else 0,
            "breaches_in_period": int(breaches[0]) if breaches else 0,
        }
    except Exception as e:
        return {"status": "feature_pending", "error": failure_message(logger, "read SLA metrics", e)}


# ---- B2.3 Workflow versioning (direct SQL) ----

async def _handle_list_workflow_versions(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    from core.tenant_context import writer_tenant
    rows = (await db.execute(
        text("SELECT version, created_by, created_at, change_summary FROM mcp_workflow_versions WHERE workflow_id = :w AND tenant_id = :t ORDER BY version DESC"),
        {"w": arguments["workflow_id"], "t": writer_tenant(db)},
    )).all()
    return {
        "workflow_id": arguments["workflow_id"],
        "versions": [
            {"version": r[0], "created_by": r[1], "created_at": str(r[2]), "change_summary": r[3]}
            for r in rows
        ],
    }


async def _handle_get_workflow_version(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    from core.tenant_context import writer_tenant
    row = (await db.execute(
        text("SELECT version, definition_json, created_at, change_summary FROM mcp_workflow_versions WHERE workflow_id = :w AND version = :v AND tenant_id = :t"),
        {"w": arguments["workflow_id"], "v": arguments["version"], "t": writer_tenant(db)},
    )).first()
    if not row:
        raise ToolExecutionError(f"Version {arguments['version']} of {arguments['workflow_id']} not found")
    import json as _json
    try:
        definition = _json.loads(row[1]) if isinstance(row[1], str) else row[1]
    except Exception:
        definition = row[1]
    return {
        "workflow_id": arguments["workflow_id"],
        "version": row[0],
        "definition": definition,
        "created_at": str(row[2]),
        "change_summary": row[3],
    }


async def _handle_rollback_workflow(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    # Feature_pending — requires writing a new version from target_version
    # back to the workflow, which needs WorkflowService integration.
    return {
        "status": "feature_pending",
        "available": False,
        "message": "Rollback requires WorkflowService integration; list/get/compare are available now.",
        "workflow_id": arguments["workflow_id"],
        "target_version": arguments["target_version"],
    }


async def _handle_compare_workflow_versions(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import json as _json

    from sqlalchemy import text
    from core.tenant_context import writer_tenant

    rows = (await db.execute(
        text("SELECT version, definition_json FROM mcp_workflow_versions WHERE workflow_id = :w AND tenant_id = :t AND version IN (:a, :b)"),
        {"w": arguments["workflow_id"], "t": writer_tenant(db), "a": arguments["version_a"], "b": arguments["version_b"]},
    )).all()
    defs = {}
    for r in rows:
        try:
            defs[r[0]] = _json.loads(r[1]) if isinstance(r[1], str) else r[1]
        except Exception:
            defs[r[0]] = {}
    a = defs.get(arguments["version_a"]) or {}
    b = defs.get(arguments["version_b"]) or {}
    # Simple diff: node-count, edges-count
    a_nodes = len(a.get("nodes", []) if isinstance(a, dict) else [])
    b_nodes = len(b.get("nodes", []) if isinstance(b, dict) else [])
    return {
        "workflow_id": arguments["workflow_id"],
        "version_a": arguments["version_a"],
        "version_b": arguments["version_b"],
        "summary": {
            "nodes_a": a_nodes,
            "nodes_b": b_nodes,
            "nodes_delta": b_nodes - a_nodes,
        },
        "definition_a": a,
        "definition_b": b,
    }


# ---- B2.4 RBAC (direct SQL against mcp_roles / mcp_role_permissions / mcp_user_roles) ----

async def _handle_list_roles(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    from core.tenant_context import get_current_tenant_id
    tenant_id = get_current_tenant_id()
    rows = (await db.execute(
        text("SELECT id, name, description, is_system FROM mcp_roles WHERE tenant_id = :t"),
        {"t": tenant_id},
    )).all()
    return {
        "roles": [
            {"id": r[0], "name": r[1], "description": r[2], "is_system": r[3]}
            for r in rows
        ],
        "count": len(rows),
    }


async def _handle_get_role(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    from core.tenant_context import writer_tenant

    tenant_id = writer_tenant(db)
    role = (await db.execute(
        text("SELECT id, name, description, is_system FROM mcp_roles WHERE id = :id AND tenant_id = :t"),
        {"id": arguments["role_id"], "t": tenant_id},
    )).first()
    if not role:
        raise ToolExecutionError(f"Role {arguments['role_id']} not found")
    perms = (await db.execute(
        text("SELECT resource, action, scope FROM mcp_role_permissions WHERE role_id = :id AND tenant_id = :t"),
        {"id": arguments["role_id"], "t": tenant_id},
    )).all()
    return {
        "id": role[0], "name": role[1], "description": role[2], "is_system": role[3],
        "permissions": [
            {"resource": p[0], "action": p[1], "scope": p[2]} for p in perms
        ],
    }


async def _require_role_admin(db: AsyncSession, user_id: str, tenant_id: str) -> None:
    """Roles are the tenant's: only its administrator (or a superuser) creates, grants or revokes
    them. The write:roles scope alone is not enough, since any member can mint a key with it."""
    from core.iam_access import iam_caller_for_user

    if not (await iam_caller_for_user(db, user_id, tenant_id)).sees_all:
        raise ToolExecutionError("Only an administrator of this organization can manage its roles")


async def _handle_create_role(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import uuid
    from sqlalchemy import text
    from core.tenant_context import writer_tenant

    role_id = str(uuid.uuid4())
    tenant_id = writer_tenant(db)
    await _require_role_admin(db, user_id, tenant_id)
    try:
        await db.execute(
            text(
                "INSERT INTO mcp_roles (id, tenant_id, name, description, is_system) "
                "VALUES (:id, :t, :name, :desc, false)"
            ),
            {"id": role_id, "t": tenant_id, "name": arguments["name"],
             "desc": arguments.get("description")},
        )
        for perm in (arguments.get("permissions") or []):
            await db.execute(
                text(
                    "INSERT INTO mcp_role_permissions (id, role_id, resource, action, scope) "
                    "VALUES (:id, :r, :res, :act, :scope)"
                ),
                {"id": str(uuid.uuid4()), "r": role_id,
                 "res": perm["resource"], "act": perm["action"], "scope": perm.get("scope")},
            )
        await db.commit()
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "create the role", e)) from None
    return {"role_id": role_id, "name": arguments["name"]}


async def _handle_grant_role(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import uuid
    from sqlalchemy import text
    from core.tenant_context import writer_tenant

    tenant_id = writer_tenant(db)
    await _require_role_admin(db, user_id, tenant_id)
    role = (await db.execute(
        text("SELECT id FROM mcp_roles WHERE id = :r AND tenant_id = :t"),
        {"r": arguments["role_id"], "t": tenant_id},
    )).first()
    if not role:
        raise ToolExecutionError(f"Role {arguments['role_id']} not found")
    try:
        await db.execute(
            text(
                "INSERT INTO mcp_user_roles (id, user_id, role_id, tenant_id, granted_by) "
                "VALUES (:id, :u, :r, :t, :by) ON CONFLICT DO NOTHING"
            ),
            {"id": str(uuid.uuid4()), "u": arguments["user_id"],
             "r": arguments["role_id"], "t": tenant_id, "by": user_id},
        )
        await db.commit()
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "grant the role", e)) from None
    return {"user_id": arguments["user_id"], "role_id": arguments["role_id"], "granted": True}


async def _handle_revoke_role(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    from core.tenant_context import get_current_tenant_id

    tenant_id = get_current_tenant_id()
    await _require_role_admin(db, user_id, tenant_id)
    try:
        await db.execute(
            text("DELETE FROM mcp_user_roles WHERE user_id = :u AND role_id = :r AND tenant_id = :t"),
            {"u": arguments["user_id"], "r": arguments["role_id"], "t": tenant_id},
        )
        await db.commit()
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "revoke the role", e)) from None
    return {"user_id": arguments["user_id"], "role_id": arguments["role_id"], "revoked": True}


async def _handle_list_permissions(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    # Static catalog — one entry per scope in our taxonomy
    from .scopes import READ, WRITE
    perms = []
    for s in sorted(READ):
        _, resource = s.split(":", 1)
        perms.append({"resource": resource, "action": "read", "scope": s})
    for s in sorted(WRITE):
        _, resource = s.split(":", 1)
        perms.append({"resource": resource, "action": "write", "scope": s})
    return {"permissions": perms, "count": len(perms)}


# ---- B2.5 Template CRUD ----

async def _handle_create_template(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "name", "category")

    try:
        from services.workflow_template_service import create_workflow_template_service
        svc = create_workflow_template_service()
        method = getattr(svc, "create_template", None)
        if not method:
            return {"status": "feature_pending", "available": False}
        result = await method(
            db=db, user_id=user_id,
            name=arguments["name"],
            description=arguments.get("description"),
            category=arguments["category"],
            definition=arguments.get("definition"),
            parameters_schema=arguments.get("parameters_schema"),
            source_workflow_id=arguments.get("source_workflow_id"),
        )
        return {"template_id": str(getattr(result, "id", result))}
    except Exception as e:
        return {"status": "feature_pending", "available": False,
                "error": failure_message(logger, "create the template", e)}


async def _handle_update_template(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "template_id")

    try:
        from services.workflow_template_service import create_workflow_template_service
        svc = create_workflow_template_service()
        method = getattr(svc, "update_template", None)
        if not method:
            return {"status": "feature_pending", "available": False}
        result = await method(
            db=db, user_id=user_id,
            template_id=arguments["template_id"],
            definition=arguments.get("definition"),
            parameters_schema=arguments.get("parameters_schema"),
            change_summary=arguments.get("change_summary"),
        )
        return {"template_id": arguments["template_id"], "updated": bool(result)}
    except Exception as e:
        return {"status": "feature_pending", "available": False,
                "error": failure_message(logger, "update the template", e)}


async def _handle_delete_template(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "template_id")

    try:
        from services.workflow_template_service import create_workflow_template_service
        svc = create_workflow_template_service()
        method = getattr(svc, "delete_template", None)
        if not method:
            return {"status": "feature_pending", "available": False}
        result = await method(db=db, user_id=user_id, template_id=arguments["template_id"])
        return {"template_id": arguments["template_id"], "deleted": bool(result)}
    except Exception as e:
        return {"status": "feature_pending", "available": False,
                "error": failure_message(logger, "delete the template", e)}


# ---- B2.6 MFA + OAuth2 admin ----

async def _handle_get_mfa_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    try:
        from services.mfa_service import MFAService
        svc = MFAService(db)
        method = getattr(svc, "get_mfa_status", None) or getattr(svc, "get_status", None)
        if method:
            return {"mfa_status": _pa_dump(await method(user_id))}
    except Exception:
        pass
    return {"status": "feature_pending", "available": False}


async def _handle_list_oauth2_clients(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from core.tenant_context import WriterTenantUnbound, writer_tenant

    # The caller's tenant, never the default tenant's when nothing bound one.
    try:
        tenant = writer_tenant(db)
    except WriterTenantUnbound:
        raise ToolExecutionError("No tenant for this caller")
    _ensure_business_sys_path()
    try:
        from sqlalchemy import select
        from aictrlnet_business.models.oauth2 import OAuth2Client  # type: ignore
        from models.user import User

        # As the REST list: the caller's own clients, or the tenant's for a platform superuser.
        # A client_credentials token acts as its creator, so another member's client is not
        # theirs to see.
        query = select(OAuth2Client).where(OAuth2Client.tenant_id == tenant)
        is_superuser = (await db.execute(
            select(User.is_superuser).where(User.id == user_id))).scalar_one_or_none()
        if not is_superuser:
            query = query.where(OAuth2Client.created_by == str(user_id))
        rows = (await db.execute(query)).scalars().all()
        return {
            "clients": [
                {"id": c.id, "client_name": c.client_name, "client_type": c.client_type,
                 "is_active": c.is_active, "allowed_scopes": c.allowed_scopes,
                 "created_at": str(getattr(c, "created_at", ""))}
                for c in rows
            ],
            "count": len(rows),
        }
    except Exception:
        return {"status": "feature_pending", "available": False, "clients": []}


async def _handle_revoke_oauth2_token(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "token_id")
    _ensure_business_sys_path()
    from aictrlnet_business.services.oauth2_service_async import OAuth2ServiceAsync  # type: ignore
    from core.error_refs import log_failure

    # A user's session, not a client's: it revokes the user's own tokens, issued
    # to any of their clients, and nobody else's.
    token = arguments["token_id"]
    if not _caller_owner_id(user_id):
        return {"token_id": token, "revoked": False}
    try:
        svc = OAuth2ServiceAsync(db)
        revoked = await svc.revoke_token(token, user_id=user_id)
        revoked = await svc.revoke_refresh_token(token, user_id=user_id) or revoked
    except Exception as e:
        # A failed revoke is an error the caller must see, never "not available".
        ref = log_failure(logger, "revoke an OAuth token", e)
        raise ToolExecutionError(f"Failed to revoke the token (ref {ref})") from None
    return {"token_id": token, "revoked": revoked}


# ---------------------------------------------------------------------------
# Wave 7 Track B3 handlers
# ---------------------------------------------------------------------------


# ---- B3.1 File versioning (direct SQL against mcp_file_versions) ----

async def _handle_list_file_versions(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    rows = (await db.execute(
        text("SELECT version, file_size, checksum_sha256, created_at FROM mcp_file_versions "
             "WHERE file_id = :f AND created_by = :u ORDER BY version DESC"),
        {"f": arguments["file_id"], "u": str(user_id)},
    )).all()
    return {
        "file_id": arguments["file_id"],
        "versions": [
            {"version": r[0], "size": r[1], "checksum": r[2], "created_at": str(r[3])}
            for r in rows
        ],
    }


async def _handle_get_file_version(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    row = (await db.execute(
        text("SELECT version, storage_path, file_size, checksum_sha256, content_type, created_at "
             "FROM mcp_file_versions WHERE file_id = :f AND version = :v AND created_by = :u"),
        {"f": arguments["file_id"], "v": arguments["version"], "u": str(user_id)},
    )).first()
    if not row:
        raise ToolExecutionError(f"Version {arguments['version']} of {arguments['file_id']} not found")
    return {
        "file_id": arguments["file_id"], "version": row[0], "storage_path": row[1],
        "size": row[2], "checksum": row[3], "content_type": row[4], "created_at": str(row[5]),
    }


async def _handle_generate_signed_file_url(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {
        "status": "feature_pending",
        "available": False,
        "message": "Signed-URL generation requires object-store integration (S3/GCS/Azure Blob).",
        "file_id": arguments["file_id"],
    }


async def _handle_delete_file_version(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    from sqlalchemy import text
    try:
        # Only the caller's own versions (the table has no tenant isolation).
        result = await db.execute(
            text("DELETE FROM mcp_file_versions WHERE file_id = :f AND version = :v AND created_by = :u"),
            {"f": arguments["file_id"], "v": arguments["version"], "u": str(user_id)},
        )
        await db.commit()
    except Exception as e:
        raise ToolExecutionError(failure_message(logger, "delete the file version", e)) from None
    if not result.rowcount:
        raise ToolExecutionError(f"Version {arguments['version']} of {arguments['file_id']} not found")
    return {"file_id": arguments["file_id"], "version": arguments["version"], "deleted": True}


# ---- B3.2 Notification preferences ----

async def _handle_get_notification_preferences(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {"status": "feature_pending", "available": False, "preferences": {}}


async def _handle_update_notification_preferences(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {"status": "feature_pending", "available": False}


async def _handle_set_channel_notification_rules(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {"status": "feature_pending", "available": False, "channel_type": arguments["channel_type"]}


async def _handle_set_notification_frequency(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {"status": "feature_pending", "available": False, "frequency": arguments["frequency"]}


# ---- B3.3 Federation ----
# Federated instances are the platform's own peers: like the REST federation routes, only the
# platform operator (a superuser) registers, lists or probes them, and a peer's key is never
# returned. Sharing a resource with a peer has nothing behind it yet, so that tool refuses and says so.

FEDERATED_SHARING_NOT_AVAILABLE = "Sharing with a federated instance isn't available yet."


def _federation_service(db: AsyncSession, caller: Optional["MCPCaller"], user_id: str):
    if not _principal(caller, user_id).is_superuser:
        raise ToolExecutionError("Federated instances are managed by the platform operator only")
    _ensure_enterprise_sys_path()
    try:
        from aictrlnet_enterprise.services.federation import FederationService  # type: ignore
    except ImportError:
        raise ToolExecutionError("Federation is an Enterprise feature")
    return FederationService(db)


def _federated_peer(instance) -> Dict[str, Any]:
    """A peer as the tools show it: never its key."""
    status = getattr(instance, "status", None)
    return {
        "id": str(instance.id),
        "name": instance.name,
        "base_url": instance.base_url,
        "status": getattr(status, "value", status),
        "capabilities": instance.capabilities or {},
    }


async def _handle_register_federated_peer(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    svc = _federation_service(db, caller, user_id)
    if not arguments.get("shared_secret"):
        raise ToolExecutionError("shared_secret is required: the peer's API key for this platform")
    try:
        instance = await svc.create_instance(
            name=arguments["peer_name"], base_url=arguments["peer_url"], api_key=arguments["shared_secret"])
    except InvalidRequest as exc:
        raise ToolExecutionError(str(exc)) from exc
    except ValueError as exc:
        raise ToolExecutionError(failure_message(logger, "register the federated peer", exc)) from None
    return {"peer": _federated_peer(instance)}


async def _handle_list_federated_peers(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    svc = _federation_service(db, caller, user_id)
    return {"peers": [_federated_peer(i) for i in await svc.list_instances()]}


async def _handle_discover_federated_capabilities(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    svc = _federation_service(db, caller, user_id)
    instance = await svc.get_instance(arguments["peer_id"])
    if instance is None:
        raise ToolExecutionError(f"Federated instance {arguments['peer_id']} not found")
    reachable = await svc._test_connection(instance)
    return {"peer_id": str(instance.id), "reachable": bool(reachable),
            "capabilities": instance.capabilities or {}}


async def _handle_share_resource_with_peer(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str,
    caller: Optional["MCPCaller"] = None,
) -> Dict[str, Any]:
    raise ToolExecutionError(FEDERATED_SHARING_NOT_AVAILABLE)


# ---- B3.4 Template versioning ----

async def _handle_list_template_versions(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    import uuid

    from sqlalchemy import select, text

    from models.workflow_templates import WorkflowTemplate
    from services.workflow_template_service import create_workflow_template_service

    # mcp_template_versions has no tenant column: the template's own access rule (public, system,
    # owner, or shared with the caller) is the only check, as for the template itself.
    template_id = arguments["template_id"]
    try:
        key = uuid.UUID(str(template_id))
    except ValueError:
        raise ToolExecutionError(f"Template {template_id} not found") from None
    template = (await db.execute(
        select(WorkflowTemplate).where(WorkflowTemplate.id == key)
    )).scalar_one_or_none()
    if template is None or not await create_workflow_template_service()._can_access_template(
            db, template, user_id):
        raise ToolExecutionError(f"Template {template_id} not found")
    rows = (await db.execute(
        text("SELECT version, change_summary, created_by, created_at FROM mcp_template_versions WHERE template_id = :t ORDER BY version DESC"),
        {"t": arguments["template_id"]},
    )).all()
    return {
        "template_id": arguments["template_id"],
        "versions": [
            {"version": r[0], "change_summary": r[1], "created_by": r[2], "created_at": str(r[3])}
            for r in rows
        ],
    }


async def _handle_configure_update_notifications(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {"status": "feature_pending", "available": False}


# ---- B3.5 Canvas ----

_BLOCK_TYPES = [
    {"type": "chart", "description": "Line / bar / pie / scatter visualizations"},
    {"type": "table", "description": "Tabular data with sorting + filtering"},
    {"type": "form", "description": "Interactive form for gathering input"},
    {"type": "diagram", "description": "Flow / tree / network diagrams"},
    {"type": "log", "description": "Streaming log output"},
    {"type": "text", "description": "Markdown / rich text"},
]


async def _handle_list_block_types(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {"block_types": _BLOCK_TYPES, "count": len(_BLOCK_TYPES)}


async def _handle_create_canvas_block(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {
        "status": "feature_pending",
        "available": False,
        "message": "Canvas block creation is a frontend rendering contract — the backend does not persist canvas blocks today.",
        "block_type": arguments["block_type"],
    }


async def _handle_render_canvas(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    return {
        "status": "feature_pending",
        "available": False,
        "message": "Canvas rendering is client-side only — clients consume block-shaped JSON and render.",
    }


# ---- B3.6 Org discovery polling ----

async def _handle_get_org_discovery_status(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    """The caller's tenant's discovery status (one profile per tenant)."""
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.org_discovery_service import OrgDiscoveryService  # type: ignore
    except ImportError:
        raise ToolExecutionError("Org discovery requires the Business edition or higher")
    return {"status": _pa_dump(await OrgDiscoveryService(db).get_scan_status(_org_tenant_id(db)))}


async def _handle_get_org_discovery_logs(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _ensure_business_sys_path()
    try:
        from aictrlnet_business.services.org_discovery_service import OrgDiscoveryService  # type: ignore
    except ImportError:
        raise ToolExecutionError("Org discovery requires the Business edition or higher")
    logs = await OrgDiscoveryService(db).get_scan_logs(
        _org_tenant_id(db), limit=int(arguments.get("limit", 100)), scan_id=arguments.get("scan_id"),
    )
    return {"logs": logs, "count": len(logs)}


# ---- B3.7 Adapter runtime discovery ----

async def _handle_list_discovered_adapters_by_capability(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    _require(arguments, "capability")

    try:
        from services.adapter import AdapterService
        svc = AdapterService(db)
        adapters, total = await svc.discover_adapters(
            edition="community", limit=200, search=arguments["capability"],
        )
        return {
            "capability": arguments["capability"],
            "adapters": [
                {"id": str(a.id), "name": a.name, "capabilities": getattr(a, "capabilities", None)}
                for a in adapters
            ],
            "count": len(adapters),
        }
    except Exception as e:
        return {"status": "feature_pending", "error": failure_message(logger, "list discovered adapters", e)}


async def _handle_rescan_adapter_registry(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    try:
        from services.adapter import AdapterService
        svc = AdapterService(db)
        method = getattr(svc, "rescan_registry", None) or getattr(svc, "refresh", None)
        if method:
            result = await method()
            return {"rescanned": True, "result": _pa_dump(result)}
    except Exception:
        pass
    return {"status": "feature_pending", "available": False}


# ---- B3.8 Resource pools ----

async def _handle_list_resource_pools(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    try:
        from services.resource_pool_service import ResourcePoolService  # type: ignore
        svc = ResourcePoolService(db)
        method = getattr(svc, "list_pools", None) or getattr(svc, "list", None)
        if method:
            return {"pools": _pa_dump(await method())}
    except Exception:
        pass
    return {"pools": [], "status": "feature_pending"}


async def _handle_allocate_resource(
    arguments: Dict[str, Any], db: AsyncSession, user_id: str
) -> Dict[str, Any]:
    try:
        from services.resource_pool_service import ResourcePoolService  # type: ignore
        svc = ResourcePoolService(db)
        method = getattr(svc, "allocate", None)
        if method:
            result = await method(
                pool_id=arguments["pool_id"],
                allocation_size=arguments["allocation_size"],
                assignee_type=arguments.get("assignee_type"),
                assignee_id=arguments.get("assignee_id"),
                user_id=user_id,
            )
            return {"allocation": _pa_dump(result)}
    except Exception:
        pass
    return {"status": "feature_pending", "available": False}


TOOL_HANDLERS = {
    # Original 11
    "create_workflow": _handle_create_workflow,
    "list_workflows": _handle_list_workflows,
    "get_workflow": _handle_get_workflow,
    "execute_workflow": _handle_execute_workflow,
    "get_execution_status": _handle_get_execution_status,
    "list_templates": _handle_list_templates,
    "assess_quality": _handle_assess_quality,
    "send_message": _handle_send_message,
    "evaluate_policy": _handle_evaluate_policy,
    "list_policies": _handle_list_policies,
    "check_compliance": _handle_check_compliance,
    # Wave 1: Adapters (Layer 1)
    "list_adapters": _handle_list_adapters,
    "get_adapter": _handle_get_adapter,
    "list_my_adapter_configs": _handle_list_my_adapter_configs,
    "test_adapter_config": _handle_test_adapter_config,
    # Wave 1: NL entry
    "nl_to_workflow": _handle_nl_to_workflow,
    "analyze_intent": _handle_analyze_intent,
    # Wave 1: Autonomy (Control Spectrum)
    "get_workflow_autonomy": _handle_get_workflow_autonomy,
    "preview_autonomy": _handle_preview_autonomy,
    "set_workflow_autonomy": _handle_set_workflow_autonomy,
    # Wave 1: Self-extending (Layer 2)
    "research_api": _handle_research_api,
    "generate_adapter": _handle_generate_adapter,
    "self_extend": _handle_self_extend,
    "list_generated_adapters": _handle_list_generated_adapters,
    "get_generated_adapter_status": _handle_get_generated_adapter_status,
    "get_generated_adapter_source": _handle_get_generated_adapter_source,
    "approve_adapter": _handle_approve_adapter,
    "reject_adapter": _handle_reject_adapter,
    "activate_adapter": _handle_activate_adapter,
    # Wave 1: Browser (Layer 3)
    "browser_execute": _handle_browser_execute,
    # Wave 1: Approvals (Layer 4)
    "list_pending_approvals": _handle_list_pending_approvals,
    "get_approval": _handle_get_approval,
    "approve_request": _handle_approve_request,
    "reject_request": _handle_reject_request,
    # Wave 2: API-key + subscription introspection
    "list_api_keys": _handle_list_api_keys,
    "get_api_key_usage": _handle_get_api_key_usage,
    "get_subscription": _handle_get_subscription,
    "get_upgrade_options": _handle_get_upgrade_options,
    # Wave 2: AI governance visibility
    "list_ai_policies": _handle_list_ai_policies,
    "create_policy": _handle_create_policy,
    "get_ai_audit_logs": _handle_get_ai_audit_logs,
    "list_violations": _handle_list_violations,
    # Wave 3: Trial metering surface
    "get_trial_status": _handle_get_trial_status,
    "get_usage_report": _handle_get_usage_report,
    # Wave 4: Tasks
    "create_task": _handle_create_task,
    "list_tasks": _handle_list_tasks,
    "get_task": _handle_get_task,
    "update_task": _handle_update_task,
    "complete_task": _handle_complete_task,
    # Wave 4: Memory
    "get_memory": _handle_get_memory,
    "set_memory": _handle_set_memory,
    "delete_memory": _handle_delete_memory,
    # Wave 4: Conversations + Channels
    "list_conversations": _handle_list_conversations,
    "get_conversation": _handle_get_conversation,
    "list_linked_channels": _handle_list_linked_channels,
    "request_channel_link_code": _handle_request_channel_link_code,
    "unlink_channel": _handle_unlink_channel,
    "send_channel_message": _handle_send_channel_message,
    "list_notifications": _handle_list_notifications,
    "mark_notification_read": _handle_mark_notification_read,
    # Wave 4: Knowledge
    "query_knowledge": _handle_query_knowledge,
    "suggest_next_actions": _handle_suggest_next_actions,
    "get_capabilities_summary": _handle_get_capabilities_summary,
    # Wave 4: Templates
    "search_templates": _handle_search_templates,
    "instantiate_template": _handle_instantiate_template,
    # Wave 4: Files
    "upload_file": _handle_upload_file,
    "list_staged_files": _handle_list_staged_files,
    "get_staged_file": _handle_get_staged_file,
    # Wave 4: Data Quality
    "assess_data_quality": _handle_assess_data_quality,
    "list_quality_dimensions": _handle_list_quality_dimensions,
    # Wave 4: Agents
    "list_agents": _handle_list_agents,
    "get_agent_capabilities": _handle_get_agent_capabilities,
    "set_agent_autonomy": _handle_set_agent_autonomy,
    "execute_agent": _handle_execute_agent,
    "configure_agent_identity": _handle_configure_agent_identity,
    # Wave 4: LLM Registry
    "list_llm_models": _handle_list_llm_models,
    "get_llm_recommendation": _handle_get_llm_recommendation,
    # Wave 4: Living Platform
    "list_pattern_candidates": _handle_list_pattern_candidates,
    "promote_pattern_to_template": _handle_promote_pattern_to_template,
    "org_discovery_scan": _handle_org_discovery_scan,
    "get_org_landscape": _handle_get_org_landscape,
    "get_org_recommendations": _handle_get_org_recommendations,
    "automate_company": _handle_automate_company,
    "get_company_automation_status": _handle_get_company_automation_status,
    "list_industry_packs": _handle_list_industry_packs,
    "detect_industry": _handle_detect_industry,
    "verify_quality": _handle_verify_quality,
    # Wave 5: Institute
    "list_institute_modules": _handle_list_institute_modules,
    "enroll_in_module": _handle_enroll_in_module,
    "get_certification_status": _handle_get_certification_status,
    # Wave 6: Analytics
    "query_analytics": _handle_query_analytics,
    "get_dashboard_metrics": _handle_get_dashboard_metrics,
    "get_metric_trends": _handle_get_metric_trends,
    # Wave 6: Audit
    "get_audit_logs": _handle_get_audit_logs,
    "get_audit_summary": _handle_get_audit_summary,
    # Wave 6: Compliance
    "run_compliance_check": _handle_run_compliance_check,
    "list_compliance_standards": _handle_list_compliance_standards,
    "get_enterprise_risk_assessment": _handle_get_enterprise_risk_assessment,
    # Wave 6: Organizations + Tenants
    "list_organizations": _handle_list_organizations,
    "list_tenants": _handle_list_tenants,
    # Wave 6: Federated knowledge + cross-tenant
    "federated_knowledge_query": _handle_federated_knowledge_query,
    "get_cross_tenant_insights": _handle_get_cross_tenant_insights,
    # Wave 6: Fleet management
    "list_fleet_agents": _handle_list_fleet_agents,
    "get_fleet_autonomy_summary": _handle_get_fleet_autonomy_summary,
    # Wave 6: License management
    "get_license_status": _handle_get_license_status,
    "list_license_entitlements": _handle_list_license_entitlements,
    # Wave 7 B1.1: MCP Client
    "register_mcp_server": _handle_register_mcp_server,
    "discover_mcp_server_tools": _handle_discover_mcp_server_tools,
    "invoke_external_mcp_tool": _handle_invoke_external_mcp_tool,
    "list_registered_mcp_servers": _handle_list_registered_mcp_servers,
    "unregister_mcp_server": _handle_unregister_mcp_server,
    # Wave 7 B1.2: Credentials
    "create_credential": _handle_create_credential,
    "list_credentials": _handle_list_credentials,
    "get_credential": _handle_get_credential,
    "delete_credential": _handle_delete_credential,
    "rotate_credential": _handle_rotate_credential,
    "validate_credential": _handle_validate_credential,
    # Wave 7 B1.3: Personal Agent Hub
    "get_personal_agent_config": _handle_get_personal_agent_config,
    "update_personal_agent_config": _handle_update_personal_agent_config,
    "get_personal_agent_activity": _handle_get_personal_agent_activity,
    "connect_external_agent": _handle_connect_external_agent,
    "create_personal_workflow": _handle_create_personal_workflow,
    "promote_personal_workflow": _handle_promote_personal_workflow,
    # Wave 7 B1.4: Marketplace
    "list_org_marketplace_items": _handle_list_org_marketplace_items,
    "publish_to_org_marketplace": _handle_publish_to_org_marketplace,
    "compose_marketplace_items": _handle_compose_marketplace_items,
    "sync_public_marketplace_updates": _handle_sync_public_marketplace_updates,
    # Wave 7 B1.5: External platform native execution
    "execute_n8n_workflow": _handle_execute_n8n_workflow,
    "execute_zapier_zap": _handle_execute_zapier_zap,
    "execute_make_scenario": _handle_execute_make_scenario,
    "execute_power_automate_flow": _handle_execute_power_automate_flow,
    # Wave 7 B1.6: OpenClaw + A2A
    "evaluate_runtime_action": _handle_evaluate_runtime_action,
    "get_delegation_chain": _handle_get_delegation_chain,
    "list_a2a_agents": _handle_list_a2a_agents,
    "register_runtime_webhook": _handle_register_runtime_webhook,
    "list_runtime_webhooks": _handle_list_runtime_webhooks,
    # Wave 7 B1.7: Pods + Swarm
    "form_pod": _handle_form_pod,
    "list_pods": _handle_list_pods,
    "get_pod_status": _handle_get_pod_status,
    "dispatch_swarm": _handle_dispatch_swarm,
    # Wave 7 B1.8: Framework cascading + ML matching
    "get_framework_cascade": _handle_get_framework_cascade,
    "set_framework_priority": _handle_set_framework_priority,
    "get_execution_framework_trace": _handle_get_execution_framework_trace,
    "match_agents_to_task": _handle_match_agents_to_task,
    # Wave 7 B1.9: Activity Timeline + Operations
    "get_activity_timeline": _handle_get_activity_timeline,
    "get_operations_status": _handle_get_operations_status,
    # Wave 7 B2.1: Cost
    "get_cost_analytics": _handle_get_cost_analytics,
    "get_platform_cost_estimate": _handle_get_platform_cost_estimate,
    "optimize_workflow_cost": _handle_optimize_workflow_cost,
    "analyze_cost_trends": _handle_analyze_cost_trends,
    # Wave 7 B2.2: SLA
    "create_sla": _handle_create_sla,
    "list_slas": _handle_list_slas,
    "get_sla_status": _handle_get_sla_status,
    "get_sla_violations": _handle_get_sla_violations,
    "get_sla_metrics": _handle_get_sla_metrics,
    # Wave 7 B2.3: Workflow versioning
    "list_workflow_versions": _handle_list_workflow_versions,
    "get_workflow_version": _handle_get_workflow_version,
    "rollback_workflow": _handle_rollback_workflow,
    "compare_workflow_versions": _handle_compare_workflow_versions,
    # Wave 7 B2.4: RBAC
    "list_roles": _handle_list_roles,
    "get_role": _handle_get_role,
    "create_role": _handle_create_role,
    "grant_role": _handle_grant_role,
    "revoke_role": _handle_revoke_role,
    "list_permissions": _handle_list_permissions,
    # Wave 7 B2.5: Template CRUD
    "create_template": _handle_create_template,
    "update_template": _handle_update_template,
    "delete_template": _handle_delete_template,
    # Wave 7 B2.6: MFA + OAuth2 admin
    "get_mfa_status": _handle_get_mfa_status,
    "list_oauth2_clients": _handle_list_oauth2_clients,
    "revoke_oauth2_token": _handle_revoke_oauth2_token,
    # Wave 7 B3.1: File versioning
    "list_file_versions": _handle_list_file_versions,
    "get_file_version": _handle_get_file_version,
    "generate_signed_file_url": _handle_generate_signed_file_url,
    "delete_file_version": _handle_delete_file_version,
    # Wave 7 B3.2: Notification preferences
    "get_notification_preferences": _handle_get_notification_preferences,
    "update_notification_preferences": _handle_update_notification_preferences,
    "set_channel_notification_rules": _handle_set_channel_notification_rules,
    "set_notification_frequency": _handle_set_notification_frequency,
    # Wave 7 B3.3: Federation
    "register_federated_peer": _handle_register_federated_peer,
    "list_federated_peers": _handle_list_federated_peers,
    "discover_federated_capabilities": _handle_discover_federated_capabilities,
    "share_resource_with_peer": _handle_share_resource_with_peer,
    # Wave 7 B3.4: Template versioning
    "list_template_versions": _handle_list_template_versions,
    "configure_update_notifications": _handle_configure_update_notifications,
    # Wave 7 B3.5: Canvas rendering
    "list_block_types": _handle_list_block_types,
    "create_canvas_block": _handle_create_canvas_block,
    "render_canvas": _handle_render_canvas,
    # Wave 7 B3.6: Org discovery polling
    "get_org_discovery_status": _handle_get_org_discovery_status,
    "get_org_discovery_logs": _handle_get_org_discovery_logs,
    # Wave 7 B3.7: Adapter runtime discovery
    "list_discovered_adapters_by_capability": _handle_list_discovered_adapters_by_capability,
    "rescan_adapter_registry": _handle_rescan_adapter_registry,
    # Wave 7 B3.8: Resource pools
    "list_resource_pools": _handle_list_resource_pools,
    "allocate_resource": _handle_allocate_resource,
}
