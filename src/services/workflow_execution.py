"""Workflow execution service for orchestrating workflow runs."""

from typing import List, Optional, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, and_, or_, func, text
from sqlalchemy.orm import selectinload
from datetime import datetime, timedelta
import uuid
import asyncio
import logging
import json

from models.workflow_execution import (
    WorkflowExecution, NodeExecution, WorkflowCheckpoint,
    WorkflowTrigger, WorkflowSchedule,
    WorkflowExecutionStatus, NodeExecutionStatus
)
from models.community import WorkflowDefinition, WorkflowInstance
from models.iam import IAMAgent, IAMMessage, IAMMessageType
from schemas.workflow_execution import (
    WorkflowExecutionCreate, WorkflowExecutionResponse,
    NodeExecutionResponse, WorkflowCheckpointCreate,
    WorkflowTriggerCreate, WorkflowScheduleCreate
)
from services.iam import IAMService
from services import run_ownership
from services.schedule_utils import compute_next_run
from nodes.executor import NodeExecutor
from nodes.models import ExecutionHandedOff
from nodes.registry import node_registry
from events.event_bus import event_bus
from core import background_tasks
from core.database import get_session_maker
from core.tenant_context import get_current_tenant_id
from core.utc import as_utc
from core.exceptions import InvalidRequest

logger = logging.getLogger(__name__)

# A run in one of these states is finished; a late driver never rewrites it.
FINISHED_EXECUTION_STATUSES = (
    WorkflowExecutionStatus.COMPLETED,
    WorkflowExecutionStatus.FAILED,
    WorkflowExecutionStatus.CANCELLED,
)


# What a run says when it ended because it was stopped, not because a step failed: its task was
# cancelled (the worker shut down) or its process died (found by `end_stranded_runs`).
STOPPED_RUN_ERROR = ("The run was stopped before it finished: the server running it stopped or "
                     "restarted. Start it again to retry.")

# A RUNNING or PENDING run with no recorded driver (written before drivers were recorded, see
# services.run_ownership) and no write to it or its steps for this long has no process running it.
# Four times the longest step timeout a shipped template sets (1800 s); waits on people and jobs
# pause the run instead (PAUSED), so they never count.
STRANDED_RUN_AFTER_SECONDS = 2 * 3600

# The states a run is in while a process is driving it.
DRIVEN_EXECUTION_STATUSES = (WorkflowExecutionStatus.PENDING, WorkflowExecutionStatus.RUNNING)


def stopped_status_update_statement(execution_id: uuid.UUID):
    """End a run that was stopped, if it is still pending or running: a run someone cancelled, a
    run that finished, and a run that paused (to wait on a person or a job) are left as they are."""
    now = datetime.utcnow()
    return (
        update(WorkflowExecution)
        .where(WorkflowExecution.id == execution_id)
        .where(WorkflowExecution.status.in_(DRIVEN_EXECUTION_STATUSES))
        .values(status=WorkflowExecutionStatus.FAILED, completed_at=now,
                error_details={"error": STOPPED_RUN_ERROR})
        .execution_options(synchronize_session=False)
    )


async def end_stranded_runs(older_than_seconds: int = STRANDED_RUN_AFTER_SECONDS) -> int:
    """End every run whose driving process is gone without ending it; returns how many.

    A worker that is killed outright (SIGKILL, an instance Cloud Run removes, a crash) never reaches
    the run task's handler, so its runs stay RUNNING or PENDING. A run records the process driving
    it, and the run's own task renews its heartbeat while it drives it (``services.run_ownership``);
    a RUNNING run is ended only when that heartbeat has lapsed for ``RUN_LEASE_SECONDS``, so a run a
    live task drives is never ended, however long its step takes or waits, and a run whose task
    ended without ending it is. A PENDING run (created, not yet started: no task beats for it), and
    a run with no recorded driver (written before drivers were recorded), are ended after
    ``older_than_seconds`` with no claim (for a PENDING one) or no write to it or its steps. A run
    handed to a remote agent is driven elsewhere and is left alone. Reads every tenant, so it runs
    as admin.
    """
    now = datetime.utcnow()
    cutoff = now - timedelta(seconds=older_than_seconds)
    lapsed = now - timedelta(seconds=run_ownership.RUN_LEASE_SECONDS)
    async with get_session_maker()() as db:
        db.info["is_admin"] = True
        ended = (await db.execute(text(
            "UPDATE workflow_executions e SET status = 'failed', "
            "  completed_at = (now() at time zone 'utc'), updated_at = (now() at time zone 'utc'), "
            "  error_details = CAST(:error AS jsonb) "
            "WHERE e.status::text IN ('pending', 'running') "
            "  AND COALESCE(e.context->>'assigned_agent_id', '') = '' "
            "  AND CASE WHEN e.driven_by IS NOT NULL "
            "      THEN COALESCE(e.heartbeat_at, e.created_at) "
            "           < CASE WHEN e.status::text = 'pending' THEN CAST(:cutoff AS timestamp) "
            "                  ELSE CAST(:lapsed AS timestamp) END "
            "      ELSE GREATEST(e.created_at, e.updated_at, e.started_at) < :cutoff "
            "           AND NOT EXISTS (SELECT 1 FROM node_executions n WHERE n.execution_id = e.id "
            "                           AND GREATEST(n.started_at, n.completed_at) >= :cutoff) END "
            "RETURNING e.id, COALESCE(e.metadata->>'preview', '') = 'true'"
        ), {"error": json.dumps({"error": STOPPED_RUN_ERROR}), "cutoff": cutoff, "lapsed": lapsed})).all()
        await db.commit()
    for execution_id, preview in ended:
        await publish_stopped_run(execution_id, preview=preview)
    if ended:
        logger.warning("Ended %d workflow run(s) no live process was driving", len(ended))
    return len(ended)


async def publish_stopped_run(execution_id, *, is_dry_run: bool = False, preview: bool = False) -> None:
    """The same `workflow.execution.failed` event an ordinary failure publishes, so its subscribers
    (run audit, SLA monitoring, the run-history socket, outbound webhooks) learn the run ended."""
    await event_bus.publish(
        "workflow.execution.failed",
        {"execution_id": str(execution_id), "error": STOPPED_RUN_ERROR,
         "is_dry_run": is_dry_run, "preview": preview, "stopped": True},
    )


def final_status_update_statement(execution_id: uuid.UUID, values: Dict[str, Any]):
    """The conditional UPDATE behind `_write_final_status`."""
    return (
        update(WorkflowExecution)
        .where(WorkflowExecution.id == execution_id)
        .where(WorkflowExecution.status.notin_(FINISHED_EXECUTION_STATUSES))
        .values(**values)
        .execution_options(synchronize_session=False)
    )


def collect_degraded(
    node_outputs: Dict[str, Any],
    node_inputs: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """The degraded markers a run's steps reported, as `{node_id, reason, detail}`.

    A step that did less than it was asked to (a source down, an engine that
    did not answer) puts a top-level `degraded: {"reason": str, "detail": dict}`
    in its output. The run still ends `completed`; the markers surface on the
    run's `output_data["degraded"]`. A malformed marker is ignored.

    The payload accumulates down the graph (`{**input, **output}`), and a step
    such as `end` copies its input, so a marker can reappear in a later step's
    output. With `node_inputs` given, a marker equal to the one in the step's
    own input was inherited, not raised there, and is not counted again.
    """
    degraded: List[Dict[str, Any]] = []
    for node_id, output in node_outputs.items():
        if not isinstance(output, dict) or "degraded" not in output:
            continue
        marker = output["degraded"]
        inherited = (node_inputs or {}).get(node_id)
        if isinstance(inherited, dict) and inherited.get("degraded") == marker:
            continue
        reason = marker.get("reason") if isinstance(marker, dict) else None
        if not isinstance(reason, str) or not reason:
            logger.debug("Ignoring malformed degraded marker on node %s: %r", node_id, marker)
            continue
        detail = marker.get("detail")
        degraded.append({
            "node_id": node_id,
            "reason": reason,
            "detail": detail if isinstance(detail, dict) else {},
        })
    return degraded


# Steps that branch or wait for a person: a skip_condition on them is refused.
NO_SKIP_NODE_TYPES = frozenset({
    "decision", "conditionNode", "condition", "branch", "switch",
    "approval", "approvalRequest", "humanAgent", "human_agent", "humanTask", "human_task",
})


async def definition_for(db: AsyncSession, execution: WorkflowExecution) -> Dict[str, Any]:
    """The definition a run executes: the version it started on, else the live one."""
    definition = None
    if execution.definition_version_id:
        from services.definition_versions import get_version

        version = await get_version(db, execution.definition_version_id)
        if version is not None:
            definition = version.definition
    if definition is None:
        definition = execution.workflow.definition
    return json.loads(definition) if isinstance(definition, str) else definition


# A run can carry over the steps an ended run of the same workflow version finished, and go on
# from the first step that did not finish (G135): a retry of failed work then repeats no step
# that already sent, approved or called a model.
CARRY_OVER_SOURCE_STATUSES = (WorkflowExecutionStatus.FAILED, WorkflowExecutionStatus.CANCELLED)


class CarryOverRefused(ValueError):
    """A run can't carry over another run's finished steps. ``code``: ``unknown_source`` (no such
    run here), ``other_workflow``, ``not_ended`` (not failed or cancelled), ``unpinned`` (a run
    with no recorded definition version) or ``definition_changed``."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def carry_over_plan(definition: Any, statuses: Dict[str, Any]) -> Dict[str, List[str]]:
    """The definition's step ids, in order, split into those an ended run finished (``carried``)
    and those that run again (``rerun``). ``statuses`` is the ended run's status per step id."""
    nodes = definition.get("nodes") if isinstance(definition, dict) else None
    ids = [n["id"] for n in nodes if isinstance(n, dict) and n.get("id")] if isinstance(nodes, list) else []
    done = NodeExecutionStatus.COMPLETED.value
    carried = [i for i in ids if getattr(statuses.get(i), "value", statuses.get(i)) == done]
    return {"carried": carried, "rerun": [i for i in ids if i not in carried]}


async def step_statuses(db: AsyncSession, execution_id: Any) -> Dict[str, str]:
    """Each step's status in a run, by step id."""
    rows = (await db.execute(
        select(NodeExecution.node_id, NodeExecution.status)
        .where(NodeExecution.execution_id == uuid.UUID(str(execution_id)))
    )).all()
    return {node_id: getattr(status, "value", status) for node_id, status in rows}


async def carry_over_source(
    db: AsyncSession, source_id: Any, *, workflow_id: Any, definition_version_id: Optional[str]
) -> WorkflowExecution:
    """The ended run a run of ``workflow_id`` at ``definition_version_id`` may carry over, read in
    ``db``'s tenant; raises ``CarryOverRefused`` when it may not."""
    try:
        source_uuid = uuid.UUID(str(source_id))
    except ValueError:
        raise CarryOverRefused("unknown_source", f"no run {source_id} here")
    source = (await db.execute(
        select(WorkflowExecution).where(WorkflowExecution.id == source_uuid)
    )).scalar_one_or_none()
    if source is None:
        raise CarryOverRefused("unknown_source", f"no run {source_id} here")
    if str(source.workflow_id) != str(workflow_id):
        raise CarryOverRefused("other_workflow", "the run to carry over is of another workflow")
    if source.status not in CARRY_OVER_SOURCE_STATUSES:
        raise CarryOverRefused("not_ended", f"the run to carry over is {getattr(source.status, 'value', source.status)}")
    if not source.definition_version_id or not definition_version_id:
        raise CarryOverRefused("unpinned", "a run without a recorded definition version can't be carried over")
    if str(source.definition_version_id) != str(definition_version_id):
        raise CarryOverRefused("definition_changed", "the workflow changed since the run to carry over")
    return source


def node_config_from_definition(node_def: Dict[str, Any]):
    """The NodeConfig the engine runs for one node of a workflow definition."""
    from nodes.models import NodeConfig, NodeType

    node_id = node_def.get("id", str(uuid.uuid4()))
    raw_type = node_def.get("type", "task")
    parameters = node_def.get("parameters") or node_def.get("config") or node_def.get("data") or {}
    if not isinstance(parameters, dict):
        parameters = {}
    # Flatten nested config: templates and industry templates
    # store adapter settings in data.config or config sub-dicts
    if "config" in parameters and isinstance(parameters["config"], dict):
        nested = parameters.pop("config")
        for k, v in nested.items():
            if k not in parameters:
                parameters[k] = v

    # Resolve node type — preserve raw_type as custom_node_type
    # so the registry can route to custom node implementations
    # (e.g., WebhookNode, CodeNode, AIProcessNode) instead of
    # falling back to generic TaskNode.
    try:
        node_type = NodeType(raw_type)
    except ValueError:
        node_type = NodeType.TASK  # fallback for unknown enum values

    # Always set custom_node_type so the registry checks custom
    # implementations first — handles both enum misses (code,
    # ai_process, notification) and enum hits that have custom
    # registrations (webhook, approval, loop, parallel).
    if "custom_node_type" not in parameters:
        parameters["custom_node_type"] = raw_type

    # Honor a per-node lifecycle timeout from the definition
    # ("timeout_seconds" in the node's config/data). Without
    # this every node gets NodeConfig's 300s default, which a
    # multi-engine GEO audit loop (36 sequential probes)
    # cannot fit. Distinct from nodes' internal "timeout"
    # params (per-HTTP-request / subprocess budgets).
    try:
        timeout_seconds = int(parameters.get("timeout_seconds", 300))
    except (TypeError, ValueError):
        timeout_seconds = 300

    # A step skipped by its condition hands its input on to the next step.
    # Never on a branch or a human gate: a skipped decision would run every
    # branch after it, and a skipped approval would bypass the person.
    skip_condition = parameters.get("skip_condition")
    if isinstance(skip_condition, str) and skip_condition.strip() and (
        raw_type in NO_SKIP_NODE_TYPES or node_type in (NodeType.DECISION, NodeType.APPROVAL, NodeType.HUMAN_TASK)
    ):
        raise ValueError(
            f"Node '{node_id}' ({raw_type}) can't have a skip_condition: a decision or approval "
            f"step is never skipped. Required: remove skip_condition from this step."
        )

    return NodeConfig(
        id=node_id,
        name=node_def.get("name") or node_id,
        type=node_type,
        parameters=parameters,
        timeout_seconds=timeout_seconds,
        skip_condition=skip_condition if isinstance(skip_condition, str) and skip_condition.strip() else None,
    )

# The app's registry of background tasks (core.background_tasks), which keeps
# the strong reference each run needs. Kept under this name for the callers and
# tests that read it; it holds every registered task, not only workflow runs.
_background_tasks: set = background_tasks.TASKS


class WorkflowExecutionService:
    """Service for managing workflow execution."""
    
    def __init__(self, db: AsyncSession, edition: str = "community"):
        self.db = db
        self.edition = edition
        self.node_executor = NodeExecutor()
        self.iam_service = IAMService(db)
    
    async def create_execution(
        self,
        workflow_id: str,
        input_data: Optional[Dict[str, Any]] = None,
        triggered_by: str = "manual",
        trigger_metadata: Optional[Dict[str, Any]] = None,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> WorkflowExecutionResponse:
        """Create a new workflow execution."""
        # Get workflow definition
        result = await self.db.execute(
            select(WorkflowDefinition)
            .where(WorkflowDefinition.id == str(workflow_id))
        )
        workflow = result.scalar_one_or_none()
        
        if not workflow:
            raise InvalidRequest(f"Workflow {workflow_id} not found")
        
        if not workflow.active:
            raise InvalidRequest(f"Workflow {workflow_id} is not active")

        # Every run counts against the workflow's tenant's plan, however it
        # starts (REST, schedule, trigger, chat tool).
        from core.enforcement_dependency import enforce_limit
        from core.enforcement_simple import LimitType
        await enforce_limit(self.db, workflow.tenant_id or tenant_id, LimitType.EXECUTIONS)

        from services.definition_versions import current_version_id, get_version
        from services.execution_hooks import run_pre_execution_hooks

        await run_pre_execution_hooks(tenant_id, str(workflow_id))
        # Hooks may edit the definition on their own sessions: read the
        # workflow and its newest version afresh, after they have run.
        await self.db.refresh(workflow)
        if not workflow.active:
            raise InvalidRequest(f"Workflow {workflow_id} is not active")
        version_id = await current_version_id(self.db, str(workflow_id))
        version = await get_version(self.db, version_id) if version_id else None

        # Extract dry-run flag from trigger_metadata and store in context
        is_dry_run = (trigger_metadata or {}).get("is_dry_run", False)
        # A preview run is independent of dry run: its own flag, and the
        # steps its caller asks to run for real.
        preview = bool((trigger_metadata or {}).get("preview", False))
        run_context = {
            "workflow_name": workflow.name,
            "workflow_version": version.version if version else workflow.version,
            "is_dry_run": is_dry_run,
            "preview": preview,
        }
        if preview:
            run_context["preview_real_steps"] = list((trigger_metadata or {}).get("preview_real_steps") or [])
        if not user_id:
            # An unattended start: the workflow's owner stands behind its connections.
            from services.run_as import CONTEXT_KEY, run_as_owner

            owner = await run_as_owner(self.db, workflow)
            if owner:
                run_context[CONTEXT_KEY] = owner

        # Create execution record
        execution = WorkflowExecution(
            workflow_id=str(workflow_id),
            status=WorkflowExecutionStatus.PENDING,
            input_data=input_data or {},
            triggered_by=triggered_by,
            trigger_metadata=trigger_metadata or {},
            tenant_id=tenant_id,
            user_id=user_id,
            definition_version_id=version_id,
            context=run_context,
            # This process drives the run until another claims it (services.run_ownership).
            **run_ownership.claim(),
        )
        
        self.db.add(execution)
        await self.db.commit()
        await self.db.refresh(execution)
        
        # Publish event
        await event_bus.publish(
            "workflow.execution.created",
            {
                "execution_id": str(execution.id),
                "workflow_id": str(workflow_id),
                "triggered_by": triggered_by
            }
        )
        
        return WorkflowExecutionResponse.model_validate(execution)
    
    async def start_execution(
        self,
        execution_id: uuid.UUID,
        agent_id: Optional[uuid.UUID] = None,
        carry_over_from: Optional[uuid.UUID] = None,
    ) -> WorkflowExecutionResponse:
        """Start a workflow execution.

        With ``carry_over_from``, the steps that ended run finished are carried into this run as
        finished, with their inputs and outputs, and are not run again (G135). The ended run
        must be of this workflow at this run's definition version and have failed or been
        cancelled; otherwise this run is recorded failed and ``CarryOverRefused`` is raised.
        """
        # Get execution with workflow
        result = await self.db.execute(
            select(WorkflowExecution)
            .where(WorkflowExecution.id == execution_id)
            .options(selectinload(WorkflowExecution.workflow))
        )
        execution = result.scalar_one_or_none()
        
        if not execution:
            raise InvalidRequest(f"Execution {execution_id} not found")
        
        if execution.status != WorkflowExecutionStatus.PENDING:
            raise InvalidRequest(f"Execution {execution_id} is not in pending state")
        
        # Read the definition and build the node rows before anything is committed: a
        # malformed node used to fail here after the run was already committed RUNNING,
        # leaving a run that never ran and a failure that invited a second start.
        workflow_def = await definition_for(self.db, execution)
        nodes = workflow_def.get("nodes", [])
        malformed = [i for i, node in enumerate(nodes)
                     if not isinstance(node, dict) or not node.get("id") or not node.get("type")]
        if malformed:
            execution.status = WorkflowExecutionStatus.FAILED
            execution.completed_at = datetime.utcnow()
            execution.error_details = {
                "error": "The workflow definition has steps without an id or type",
                "node_positions": malformed,
            }
            await self.db.commit()
            raise InvalidRequest(
                f"Execution {execution_id} not started: steps at positions {malformed} have no id or type"
            )

        carried: Dict[str, NodeExecution] = {}
        if carry_over_from:
            try:
                await carry_over_source(
                    self.db, carry_over_from, workflow_id=execution.workflow_id,
                    definition_version_id=execution.definition_version_id,
                )
            except CarryOverRefused as refused:
                execution.status = WorkflowExecutionStatus.FAILED
                execution.completed_at = datetime.utcnow()
                execution.error_details = {
                    "error": "The run could not carry over the steps of the run it replaces",
                    "code": refused.code,
                    "carry_over_from": str(carry_over_from),
                }
                await self.db.commit()
                raise
            source_rows = (await self.db.execute(
                select(NodeExecution).where(
                    NodeExecution.execution_id == uuid.UUID(str(carry_over_from)),
                    NodeExecution.status == NodeExecutionStatus.COMPLETED,
                )
            )).scalars().all()
            plan = carry_over_plan(workflow_def, {row.node_id: row.status for row in source_rows})
            carried = {row.node_id: row for row in source_rows if row.node_id in plan["carried"]}
            execution.context = {**(execution.context or {}), "carried_from": str(carry_over_from)}
            execution.execution_metadata = {
                **(execution.execution_metadata or {}), "carried_over_steps": plan["carried"],
            }

        execution.status = WorkflowExecutionStatus.RUNNING
        execution.started_at = datetime.utcnow()

        # If agent_id provided, assign to specific agent
        if agent_id:
            execution.context["assigned_agent_id"] = str(agent_id)
            # Driven by the agent, not by this process: its heartbeat doesn't keep the run.
            execution.driven_by = None
        else:
            # This process drives the run it is about to spawn.
            for column, value in run_ownership.claim().items():
                setattr(execution, column, value)

        for node in nodes:
            # Industry-pack templates store node settings under `config`; the demo
            # workflow.json uses `config` too. Fall through so the row's seed
            # context isn't empty just because the author chose `config` over
            # `data`. The runtime executor at _execute_workflow_locally already
            # follows this same precedence.
            seed_context = (
                node.get("parameters")
                or node.get("config")
                or node.get("data")
                or {}
            )
            prior = carried.get(node["id"])
            if prior is not None:
                # Finished by the run this one carries over: recorded finished, not run again.
                node_execution = NodeExecution(
                    execution_id=execution_id,
                    node_id=node["id"],
                    node_type=node["type"],
                    status=NodeExecutionStatus.COMPLETED,
                    inputs=prior.inputs,
                    outputs=prior.outputs,
                    started_at=prior.started_at,
                    completed_at=prior.completed_at,
                    duration_ms=prior.duration_ms,
                    execution_context={**(seed_context if isinstance(seed_context, dict) else {}),
                                       "carried_from": str(carry_over_from)},
                )
            else:
                node_execution = NodeExecution(
                    execution_id=execution_id,
                    node_id=node["id"],
                    node_type=node["type"],
                    status=NodeExecutionStatus.PENDING,
                    execution_context=seed_context,
                )
            self.db.add(node_execution)

        # The run and its node rows commit together.
        await self.db.commit()
        
        # Publish event
        await event_bus.publish(
            "workflow.execution.started",
            {
                "execution_id": str(execution_id),
                "workflow_id": str(execution.workflow_id),
                "agent_id": str(agent_id) if agent_id else None
            }
        )
        
        # If local execution (no agent), execute locally
        if not agent_id:
            # Capture tenant_id from the caller's session so the background
            # task's session can override the engine-level DEFAULT_TENANT_ID
            # RLS setting. Without this, connections from get_session_maker()
            # are locked to "default-tenant" and can't see workflows under
            # any other tenant — meaning the executor never actually runs
            # them.
            tenant_id_str = execution.tenant_id or get_current_tenant_id()
            background_tasks.spawn(
                self._execute_workflow_locally(execution_id, tenant_id=tenant_id_str),
                name=f"workflow-run-{execution_id}",
            )
        else:
            # Send execution request to agent via IAM
            await self._send_execution_to_agent(execution_id, agent_id)

        # The run has started: describing it must not turn into a failure, which would
        # invite a second start.
        try:
            await self.db.refresh(execution)
            return WorkflowExecutionResponse.model_validate(execution)
        except Exception as exc:
            logger.error(f"Execution {execution_id} started, but could not be described: {exc}")
            return WorkflowExecutionResponse.model_construct(
                id=execution_id, workflow_id=execution.workflow_id,
                status=WorkflowExecutionStatus.RUNNING, started_at=execution.started_at,
            )

    async def _execute_workflow_locally(
        self, execution_id: uuid.UUID, tenant_id: Optional[str] = None
    ):
        """Run the execution as its tenant: the session (below) and the
        request tenant context. A run started by the scheduler, a trigger, the
        approval resumer or the document dispatcher has no request, so code a
        node reaches that reads ``get_current_tenant_id()`` would otherwise
        get default-tenant."""
        # The run's heartbeat beats while this task drives it, and stops however the task ends.
        async with run_ownership.driving(execution_id):
            if not tenant_id:
                return await self._execute_workflow_in_tenant(execution_id, tenant_id)
            from core.tenant_context import TenantContext

            with TenantContext(tenant_id):
                return await self._execute_workflow_in_tenant(execution_id, tenant_id)

    async def _execute_workflow_in_tenant(
        self, execution_id: uuid.UUID, tenant_id: Optional[str] = None
    ):
        """Execute workflow locally using a dedicated DB session.

        This runs as an asyncio.create_task background task, so it must use
        its own session — the caller's session may already be mid-operation.

        tenant_id, if provided, is bound to the session so
        ``app.current_tenant_id`` is set at every transaction begin and
        Row-Level Security evaluates against the execution's actual tenant,
        including after the nodes commit or roll back. Omitting it leaves the
        engine-level DEFAULT_TENANT_ID in effect, which only exposes
        default-tenant rows.
        """
        session_maker = get_session_maker()
        async with session_maker() as db:
            execution = None
            # Bound before the try so the except handler can't NameError when
            # the failure happens before the context is loaded (which would
            # swallow the failure event and leave the row 'running' forever).
            is_dry_run = False
            preview = False
            prior_metadata = {}
            workflow_phi = False
            user_id = None
            try:
                # Scope this session to the execution's tenant for RLS. Must
                # happen before any table query below — otherwise the
                # workflow lookup is filtered out by the default-tenant
                # policy. A one-shot set_config would be lost at the first
                # commit or rollback a node makes; a bound session is
                # re-applied at every transaction begin.
                if tenant_id:
                    from core.database import bind_session_tenant
                    bind_session_tenant(db, tenant_id)
                # Get execution with all node executions
                result = await db.execute(
                    select(WorkflowExecution)
                    .where(WorkflowExecution.id == execution_id)
                    .options(
                        selectinload(WorkflowExecution.workflow),
                        selectinload(WorkflowExecution.node_executions)
                    )
                )
                execution = result.scalar_one_or_none()

                if not execution:
                    return

                # Get workflow definition
                workflow_def = await definition_for(db, execution)

                # Thread dry-run flag from execution context into workflow variables
                is_dry_run = execution.context.get("is_dry_run", False) if execution.context else False
                # Read from the stored context, so a resumed run is still a preview.
                preview = bool((execution.context or {}).get("preview", False))
                preview_real_steps = list((execution.context or {}).get("preview_real_steps") or [])
                # Kept for the failure path, where the rolled-back row can't be read.
                prior_metadata = dict(execution.execution_metadata or {})

                # Build node instances from workflow definition
                from nodes.models import (
                    WorkflowInstance as NodeWorkflowInstance,
                    NodeInstance, NodeConfig, NodeType
                )

                nodes = workflow_def.get("nodes", [])
                edges = workflow_def.get("edges", [])

                # Build edge lookup for prev/next relationships
                next_map = {}  # node_id -> [target_ids]
                prev_map = {}  # node_id -> [source_ids]
                for edge in edges:
                    src = edge.get("from") or edge.get("source")
                    tgt = edge.get("to") or edge.get("target")
                    if src and tgt:
                        next_map.setdefault(src, []).append(tgt)
                        prev_map.setdefault(tgt, []).append(src)

                node_instances = {}
                for node_def in nodes:
                    node_config = node_config_from_definition(node_def)
                    node_id = node_config.id
                    node_instances[node_id] = NodeInstance(
                        id=node_id,
                        node_config=node_config,
                        workflow_instance_id=str(execution_id),
                        previous_nodes=prev_map.get(node_id, []),
                        next_nodes=next_map.get(node_id, [])
                    )

                # Inject db session + workflow metadata into each node's context
                # so nodes like ApprovalNode and IAMNode can access the session
                # via context.get("db")
                workflow_name = execution.workflow.name if execution.workflow else ""
                user_id = str(execution.user_id) if execution.user_id else "system"
                from services.run_as import node_context_owner
                run_owner = node_context_owner(execution.context)
                tenant_id = str(execution.tenant_id) if getattr(execution, "tenant_id", None) else "default-tenant"
                # A workflow whose definition carries `phi: true` is a PHI pipeline:
                # its AI steps must state their sampling explicitly (see AdapterRequest).
                workflow_phi = bool((workflow_def or {}).get("phi"))

                # AI Control Spectrum — resolve autonomy once per execution and
                # inject into every node's context so the runtime gate can
                # read `context["autonomy"]` without per-node DB lookups.
                resolved_autonomy = await self._resolve_autonomy_for_execution(
                    db=db,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    workflow_id=str(execution.workflow_id),
                    execution=execution,
                )

                for ni in node_instances.values():
                    ni.context["db"] = db
                    ni.context["workflow_name"] = workflow_name
                    ni.context["workflow_id"] = str(execution.workflow_id)
                    ni.context["workflow_definition_id"] = str(execution.workflow_id)
                    ni.context["user_id"] = user_id
                    if run_owner:
                        ni.context["workflow_owner_id"] = run_owner
                        ni.context["owner_id"] = run_owner
                    ni.context["tenant_id"] = tenant_id
                    ni.context["workflow_instance_id"] = str(execution_id)
                    ni.context["is_dry_run"] = is_dry_run
                    ni.context["preview"] = preview
                    ni.context["preview_real_steps"] = preview_real_steps
                    ni.context["workflow_phi"] = workflow_phi
                    if resolved_autonomy is not None:
                        ni.context["autonomy"] = resolved_autonomy

                # Rehydrate state for resumed executions so the executor can
                # skip nodes that already completed on a prior run. Without
                # this, every resume re-runs every upstream node — including
                # the expensive LLM calls — and creates duplicate approval
                # rows at gate nodes when the rerun reaches them again.
                # Scoped by execution_id and gated on RESUMING so first-run
                # executions are untouched. We restore both inputs and
                # outputs because the live executor's accumulation pattern
                # is `{**input_data, **output_data}` — non-start nodes don't
                # echo their inputs in their outputs, so propagating outputs
                # alone would drop the workflow input fields across a skip.
                # A run that carried over an ended run's finished steps (G135)
                # rehydrates them the same way, from its own COMPLETED rows.
                from nodes.models import NodeStatus
                if (execution.status == WorkflowExecutionStatus.RESUMING
                        or (execution.context or {}).get("carried_from")):
                    # No populate_existing needed here (unlike the failed_rows
                    # summary below): these COMPLETED rows were committed by the
                    # PRIOR run before the pause, loaded fresh by the selectinload
                    # above in this resume task's own session, and read here
                    # BEFORE this run's executor (node_executor.execute_workflow)
                    # mutates anything — so the identity-map copies are current.
                    # If a row mutation is ever added before this point, this
                    # query must switch to populate_existing=True.
                    prior_rows = (await db.execute(
                        select(NodeExecution).where(
                            NodeExecution.execution_id == execution.id,
                            NodeExecution.status == NodeExecutionStatus.COMPLETED,
                        )
                    )).scalars().all()
                    for row in prior_rows:
                        ni = node_instances.get(row.node_id)
                        if ni is None:
                            continue
                        ni.status = NodeStatus.COMPLETED
                        ni.input_data = row.inputs or {}
                        ni.output_data = row.outputs or {}
                        ni.completed_at = row.completed_at
                        ni.duration_ms = row.duration_ms

                    # This executor now drives the run: RUNNING again, so a
                    # later approval gate pauses it and a later resume can
                    # flip it from PAUSED, as at its first gate.
                    await db.execute(
                        update(WorkflowExecution)
                        .where(WorkflowExecution.id == execution_id)
                        .where(WorkflowExecution.status == WorkflowExecutionStatus.RESUMING)
                        .values(status=WorkflowExecutionStatus.RUNNING, **run_ownership.claim())
                        .execution_options(synchronize_session=False)
                    )

                # End the setup's transaction (and commit the resume flip)
                # before the nodes run: the run can wait hours on a person,
                # and an open transaction here would hold a pooled connection,
                # idle in transaction, for all of it. A node that uses this
                # session starts its own.
                await db.commit()

                # Create workflow instance for node executor
                workflow_instance = NodeWorkflowInstance(
                    id=str(execution_id),
                    template_id=str(execution.workflow_id),
                    name=execution.workflow.name,
                    input_data=execution.input_data or {},
                    variables={
                        "_is_dry_run": is_dry_run,
                        "_preview": preview,
                        "_preview_real_steps": preview_real_steps,
                    },
                    node_instances=node_instances
                )

                # Execute workflow
                async def is_cancelled() -> bool:
                    return await self._is_execution_cancelled(execution_id, tenant_id)

                async def end_batch_transaction() -> None:
                    # Between batches no node is using the shared session, so
                    # a read a node left open is ended here instead of pinning
                    # a connection through a later step that waits on a person.
                    # Nodes commit their own writes, so a commit that fails
                    # here is a step's write the database refused: the run
                    # fails now, with that error, and no later step runs.
                    if not db.in_transaction():
                        return
                    try:
                        await db.commit()
                    except Exception:
                        await db.rollback()
                        raise

                await self.node_executor.execute_workflow(
                    workflow_instance, is_cancelled=is_cancelled,
                    between_batches=end_batch_transaction,
                )

                # Check for node failures. The node executor's error_handler
                # routes per-node exceptions into NodeExecution rows with
                # status=failed instead of re-raising, so execute_workflow
                # returns cleanly even when a critical node has failed. Mark
                # the workflow FAILED in that case so downstream readers
                # (UI, audit, polling) see the truth. (Demo bug #6.)
                # populate_existing forces a fresh read: the per-node executor
                # persists status + error_details via its OWN sessions (parallel
                # nodes can't share one AsyncSession), but `db` created these
                # NodeExecution rows as PENDING at start, so its identity map
                # would otherwise return stale objects (error_details=None) even
                # though the WHERE matched the committed FAILED rows.
                failed_rows = (
                    await db.execute(
                        select(NodeExecution)
                        .where(NodeExecution.execution_id == execution.id)
                        .where(NodeExecution.status == NodeExecutionStatus.FAILED)
                        .execution_options(populate_existing=True)
                    )
                ).scalars().all()

                completed_at = datetime.utcnow()
                duration_ms = int(
                    (as_utc(completed_at) - as_utc(execution.started_at)).total_seconds() * 1000
                )
                final_values = {
                    "completed_at": completed_at,
                    "duration_ms": duration_ms,
                    "output_data": workflow_instance.output_data,
                }

                if failed_rows:
                    final_values["status"] = WorkflowExecutionStatus.FAILED
                    final_values["error_details"] = {
                        "failed_nodes": [
                            {
                                "node_id": row.node_id,
                                "node_type": row.node_type,
                                "error": row.error_details,
                            }
                            for row in failed_rows
                        ]
                    }
                else:
                    final_values["status"] = WorkflowExecutionStatus.COMPLETED

                # Steps that did less than asked mark their output `degraded`;
                # the run stays completed and carries the markers (G53).
                degraded = collect_degraded(
                    {node_id: getattr(ni, "output_data", None)
                     for node_id, ni in workflow_instance.node_instances.items()},
                    {node_id: getattr(ni, "input_data", None)
                     for node_id, ni in workflow_instance.node_instances.items()},
                )
                if degraded:
                    final_values["output_data"] = {
                        **(workflow_instance.output_data or {}),
                        "degraded": degraded,
                    }

                # Count intercepted nodes for dry-run summary (regardless of
                # final status — a failed dry-run still reports what would
                # have been intercepted up to the failure point). Scan the
                # node instances directly: workflow_instance.output_data only
                # carries end-node output, so iterating it undercounts the
                # side-effect nodes that were simulated. This mirrors the
                # per-node "(intercepted)" markers the Monitoring UI shows.
                if is_dry_run:
                    intercepted = sum(
                        1
                        for ni in workflow_instance.node_instances.values()
                        if isinstance(getattr(ni, "output_data", None), dict)
                        and ni.output_data.get("_dry_run")
                    )
                    final_values["execution_metadata"] = {
                        **(execution.execution_metadata or {}),
                        "nodes_intercepted": intercepted
                    }

                # A preview is marked on the run, with the step it stopped
                # before when it stopped.
                if preview:
                    preview_values = {"preview": True}
                    preview_stopped = workflow_instance.metadata.get("preview_stopped")
                    if preview_stopped:
                        preview_values["preview_stopped"] = preview_stopped
                    final_values["execution_metadata"] = {
                        **final_values.get("execution_metadata", execution.execution_metadata or {}),
                        **preview_values,
                    }

                # A run that finished meanwhile (cancelled, or completed or
                # failed by another driver) keeps its status: the final write
                # only lands on a row that is not finished, and the late
                # driver publishes neither completion nor failure.
                if not await self._write_final_status(db, execution_id, final_values):
                    logger.info(f"Workflow execution {execution_id} was already finished; final status left as it was")
                    return

                # Publish completion or failure event, matching the resolved status
                if failed_rows:
                    await event_bus.publish(
                        "workflow.execution.failed",
                        {
                            "execution_id": str(execution_id),
                            "workflow_id": str(execution.workflow_id),
                            "duration_ms": duration_ms,
                            "triggered_by": execution.triggered_by,
                            "trigger_metadata": execution.trigger_metadata or {},
                            "is_dry_run": is_dry_run,
                            "preview": preview,
                            "failed_node_count": len(failed_rows),
                        }
                    )
                else:
                    await event_bus.publish(
                        "workflow.execution.completed",
                        {
                            "execution_id": str(execution_id),
                            "workflow_id": str(execution.workflow_id),
                            "duration_ms": duration_ms,
                            "triggered_by": execution.triggered_by,
                            "trigger_metadata": execution.trigger_metadata or {},
                            "is_dry_run": is_dry_run,
                            "preview": preview,
                        }
                    )

            except ExecutionHandedOff as handoff:
                logger.info(f"Workflow execution {execution_id} handed off to another driver: {handoff}")
                return
            except asyncio.CancelledError:
                # Not an Exception: without this the run skips every final write and stays RUNNING.
                await self._end_stopped_run(execution_id, tenant_id, is_dry_run=is_dry_run, preview=preview)
                raise
            except Exception as e:
                from core.phi_egress import record_phi_refusal
                from nodes.content_refs import scrub_error

                await record_phi_refusal(e, tenant_id=tenant_id, user_id=user_id, where=f"execution:{execution_id}")
                error_text = scrub_error(str(e), workflow_phi, type(e).__name__)
                if execution:
                    await db.rollback()
                    failure_values = {
                        "status": WorkflowExecutionStatus.FAILED,
                        "completed_at": datetime.utcnow(),
                        "error_details": {"error": error_text},
                    }
                    if preview:
                        failure_values["execution_metadata"] = {**prior_metadata, "preview": True}
                    written = await self._write_final_status(db, execution_id, failure_values)
                    if not written:
                        logger.info(f"Workflow execution {execution_id} was already finished; ignoring {type(e).__name__}: {error_text}")
                        return
                logger.error(f"Workflow execution failed: {error_text}")

                # Publish failure event
                await event_bus.publish(
                    "workflow.execution.failed",
                    {
                        "execution_id": str(execution_id),
                        "error": error_text,
                        "is_dry_run": is_dry_run,
                        "preview": preview,
                    }
                )
    
    async def _end_stopped_run(self, execution_id: uuid.UUID, tenant_id: Optional[str], *,
                               is_dry_run: bool = False, preview: bool = False) -> None:
        """Record that a run's task was cancelled before the run finished.

        A fresh session: the run's own one may have been cut off mid-statement."""
        try:
            async with get_session_maker()() as db:
                if tenant_id:
                    from core.database import bind_session_tenant
                    bind_session_tenant(db, tenant_id)
                result = await db.execute(stopped_status_update_statement(execution_id))
                await db.commit()
            if result.rowcount:
                logger.warning("Workflow execution %s was stopped before it finished", execution_id)
                await publish_stopped_run(execution_id, is_dry_run=is_dry_run, preview=preview)
        except Exception as exc:
            logger.warning("Could not record that workflow execution %s was stopped: %s",
                           execution_id, type(exc).__name__)

    async def _is_execution_cancelled(
        self, execution_id: uuid.UUID, tenant_id: Optional[str]
    ) -> bool:
        """Read the run's committed status on a fresh session.

        A separate session because the run's own session is shared with the
        nodes in flight, and its identity map would hide a cancel committed by
        another request.
        """
        async with get_session_maker()() as db:
            if tenant_id:
                from core.database import bind_session_tenant
                bind_session_tenant(db, tenant_id)
            status = (await db.execute(
                select(WorkflowExecution.status).where(WorkflowExecution.id == execution_id)
            )).scalar_one_or_none()
        return status == WorkflowExecutionStatus.CANCELLED

    async def _write_final_status(
        self, db: AsyncSession, execution_id: uuid.UUID, values: Dict[str, Any]
    ) -> bool:
        """Write a run's final state unless the run already finished.

        One conditional UPDATE: it lands only on a row that is not COMPLETED,
        FAILED or CANCELLED, so a late second driver (the 24h in-process
        approval waiter after the resumer finished the run) cannot overwrite a
        finished run. Returns False when the row was already finished and
        nothing was written.
        """
        result = await db.execute(final_status_update_statement(execution_id, values))
        await db.commit()
        return result.rowcount > 0

    async def _resolve_autonomy_for_execution(
        self,
        *,
        db,
        tenant_id: str,
        user_id: str,
        workflow_id: str,
        execution,
    ):
        """Resolve the effective autonomy policy once per execution.

        Prefers the Business-edition resolver (full org/dept/agent cascade);
        falls back to the Community stub when Business is not present.
        Returns a `ResolvedAutonomy` dataclass (or None if resolution fails).
        """
        # Pull agent_id / department_id / organization_id hints from the
        # execution trigger metadata if the caller set them.
        trigger_meta = getattr(execution, "trigger_metadata", None) or {}
        agent_id = trigger_meta.get("agent_id")
        organization_id = trigger_meta.get("organization_id")
        department_id = trigger_meta.get("department_id")

        resolver = None
        try:
            # Business first — full hierarchy.
            import sys as _sys
            if "/workspace/editions/business/src" not in _sys.path:
                _sys.path.insert(0, "/workspace/editions/business/src")
            from aictrlnet_business.services.autonomy_resolver import (  # type: ignore
                BusinessAutonomyResolver,
            )
            resolver = BusinessAutonomyResolver(db)
        except Exception:
            logger.debug("Business autonomy resolver unavailable, using Community stub")
            try:
                from services.autonomy_resolver import CommunityAutonomyResolver
                resolver = CommunityAutonomyResolver(db)
            except Exception:
                logger.debug("No autonomy resolver available", exc_info=True)
                return None

        try:
            return await resolver.resolve(
                tenant_id=tenant_id,
                user_id=user_id,
                agent_id=agent_id,
                workflow_id=workflow_id,
                organization_id=organization_id,
                department_id=department_id,
            )
        except Exception:
            logger.warning("Autonomy resolution failed; proceeding without policy", exc_info=True)
            return None

    async def _send_execution_to_agent(self, execution_id: uuid.UUID, agent_id: uuid.UUID):
        """Send workflow execution request to agent via IAM."""
        # Create execution request message
        message_data = {
            "recipient_id": agent_id,
            "message_type": IAMMessageType.REQUEST,
            "content": {
                "action": "execute_workflow",
                "execution_id": str(execution_id),
                "priority": "normal"
            },
            "correlation_id": f"workflow_execution_{execution_id}",
            "ttl_seconds": 3600  # 1 hour timeout
        }
        
        # Get system agent ID (workflow coordinator)
        coordinator = await self._get_or_create_coordinator_agent()
        
        # Send message via IAM
        await self.iam_service.send_message(coordinator.id, message_data)
    
    async def _get_or_create_coordinator_agent(self) -> IAMAgent:
        """Get or create this tenant's workflow coordinator, one of its system agents."""
        from core.database import session_tenant

        result = await self.db.execute(
            select(IAMAgent).where(
                IAMAgent.tenant_id == session_tenant(self.db),
                IAMAgent.owner_user_id.is_(None),
                IAMAgent.name == "workflow_coordinator",
            )
        )
        agent = result.scalar_one_or_none()
        
        if not agent:
            from schemas.iam import IAMAgentCreate
            agent_data = IAMAgentCreate(
                name="workflow_coordinator",
                agent_type="workflow",
                description="System agent for coordinating workflow execution",
                capabilities=["workflow_coordination", "execution_dispatch"],
                config={"system_agent": True}
            )
            agent = await self.iam_service.create_agent(agent_data, system=True)
        
        return agent
    
    async def update_node_execution(
        self,
        execution_id: uuid.UUID,
        node_id: str,
        status: NodeExecutionStatus,
        outputs: Optional[Dict[str, Any]] = None,
        error_details: Optional[Dict[str, Any]] = None
    ) -> NodeExecutionResponse:
        """Update node execution status."""
        result = await self.db.execute(
            select(NodeExecution)
            .where(and_(
                NodeExecution.execution_id == execution_id,
                NodeExecution.node_id == node_id
            ))
        )
        node_execution = result.scalar_one_or_none()
        
        if not node_execution:
            raise ValueError(f"Node execution not found for {node_id} in {execution_id}")
        
        # Update node execution
        node_execution.status = status
        if outputs:
            node_execution.outputs = outputs
        if error_details:
            node_execution.error_details = error_details
        
        if status == NodeExecutionStatus.RUNNING and not node_execution.started_at:
            node_execution.started_at = datetime.utcnow()
        elif status in [NodeExecutionStatus.COMPLETED, NodeExecutionStatus.FAILED]:
            node_execution.completed_at = datetime.utcnow()
            if node_execution.started_at:
                node_execution.duration_ms = int(
                    (node_execution.completed_at - node_execution.started_at).total_seconds() * 1000
                )
        
        await self.db.commit()
        await self.db.refresh(node_execution)
        
        # Publish node execution event
        await event_bus.publish(
            f"workflow.node.{status.value}",
            {
                "execution_id": str(execution_id),
                "node_id": node_id,
                "node_type": node_execution.node_type,
                "status": status.value
            }
        )
        
        return NodeExecutionResponse.model_validate(node_execution)
    
    async def create_checkpoint(
        self,
        execution_id: uuid.UUID,
        checkpoint_data: WorkflowCheckpointCreate
    ) -> WorkflowCheckpoint:
        """Create a workflow checkpoint."""
        # Verify execution exists
        result = await self.db.execute(
            select(WorkflowExecution).where(WorkflowExecution.id == execution_id)
        )
        execution = result.scalar_one_or_none()
        
        if not execution:
            raise ValueError(f"Execution {execution_id} not found")
        
        # Create checkpoint
        checkpoint = WorkflowCheckpoint(
            execution_id=execution_id,
            **checkpoint_data.model_dump()
        )
        
        self.db.add(checkpoint)
        await self.db.commit()
        await self.db.refresh(checkpoint)
        
        return checkpoint
    
    async def pause_execution(self, execution_id: uuid.UUID) -> WorkflowExecutionResponse:
        """Pause a running workflow execution."""
        result = await self.db.execute(
            select(WorkflowExecution).where(WorkflowExecution.id == execution_id)
        )
        execution = result.scalar_one_or_none()
        
        if not execution:
            raise ValueError(f"Execution {execution_id} not found")
        
        if execution.status != WorkflowExecutionStatus.RUNNING:
            raise ValueError(f"Execution {execution_id} is not running")
        
        # Update status
        execution.status = WorkflowExecutionStatus.PAUSED
        
        # Create automatic checkpoint, in the same transaction as the status
        checkpoint_data = WorkflowCheckpointCreate(
            checkpoint_type="auto",
            state_data={"paused_at": datetime.utcnow().isoformat()},
            description="Automatic checkpoint on pause"
        )
        self.db.add(WorkflowCheckpoint(execution_id=execution_id, **checkpoint_data.model_dump()))

        # Read the run back before the commit, and nothing after it: the
        # approval that paused the run waits on a person next, on this session,
        # and a read after the commit would hold its connection idle in
        # transaction until the approval's first poll.
        await self.db.flush()
        await self.db.refresh(execution)
        response = WorkflowExecutionResponse.model_validate(execution)
        await self.db.commit()
        
        # Publish pause event
        await event_bus.publish(
            "workflow.execution.paused",
            {
                "execution_id": str(execution_id),
                "workflow_id": str(response.workflow_id)
            }
        )
        
        return response
    
    async def resume_execution(
        self,
        execution_id: uuid.UUID,
        checkpoint_id: Optional[uuid.UUID] = None
    ) -> WorkflowExecutionResponse:
        """Resume a paused workflow execution."""
        result = await self.db.execute(
            select(WorkflowExecution)
            .where(WorkflowExecution.id == execution_id)
            .options(selectinload(WorkflowExecution.checkpoints))
        )
        execution = result.scalar_one_or_none()
        
        if not execution:
            raise ValueError(f"Execution {execution_id} not found")

        # A RESUMING run is accepted but not re-driven: the flip below lands
        # only on a PAUSED row, so exactly one caller starts a driver and a
        # run another driver already resumed is left to it.
        if execution.status not in (
            WorkflowExecutionStatus.PAUSED,
            WorkflowExecutionStatus.RESUMING,
        ):
            raise ValueError(
                f"Execution {execution_id} is not resumable "
                f"(status={execution.status})"
            )
        
        # If checkpoint specified, restore from it
        if checkpoint_id:
            checkpoint = next(
                (cp for cp in execution.checkpoints if cp.id == checkpoint_id),
                None
            )
            if checkpoint:
                execution.context.update(checkpoint.state_data)
        
        values = {"status": WorkflowExecutionStatus.RESUMING}
        if checkpoint_id:
            values["context"] = dict(execution.context or {})
        flipped = await self.db.execute(
            update(WorkflowExecution)
            .where(WorkflowExecution.id == execution_id)
            .where(WorkflowExecution.status == WorkflowExecutionStatus.PAUSED)
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        await self.db.commit()
        if flipped.rowcount == 0:
            await self.db.refresh(execution)
            return WorkflowExecutionResponse.model_validate(execution)

        # Resume execution — thread tenant_id so RLS resolves correctly in
        # the background task's session (see _execute_workflow_locally).
        # Strong-ref the task like the start path does (line ~184): an
        # unreferenced task can be GC'd mid-flight, leaving the execution
        # stuck in 'resuming'.
        tenant_id_str = execution.tenant_id or get_current_tenant_id()
        background_tasks.spawn(
            self._execute_workflow_locally(execution_id, tenant_id=tenant_id_str),
            name=f"workflow-run-{execution_id}",
        )
        
        await self.db.refresh(execution)
        return WorkflowExecutionResponse.model_validate(execution)
    
    async def cancel_execution(self, execution_id: uuid.UUID) -> WorkflowExecutionResponse:
        """Cancel a workflow execution.

        Idempotent: a run that already finished or was already cancelled is
        returned unchanged. A running run's executor sees the CANCELLED row
        before its next batch and stops.
        """
        result = await self.db.execute(
            select(WorkflowExecution).where(WorkflowExecution.id == execution_id)
        )
        execution = result.scalar_one_or_none()
        
        if not execution:
            raise ValueError(f"Execution {execution_id} not found")
        
        # Flip the status only if the run has not finished: a final write that
        # commits between the read above and this update must not be
        # overwritten, so the check lives in the WHERE clause.
        flipped = await self.db.execute(
            update(WorkflowExecution)
            .where(WorkflowExecution.id == execution_id)
            .where(WorkflowExecution.status.notin_([
                WorkflowExecutionStatus.COMPLETED,
                WorkflowExecutionStatus.FAILED,
                WorkflowExecutionStatus.CANCELLED,
            ]))
            .values(status=WorkflowExecutionStatus.CANCELLED, completed_at=datetime.utcnow())
            .execution_options(synchronize_session=False)
        )
        if flipped.rowcount == 0:
            await self.db.commit()
            await self.db.refresh(execution)
            return WorkflowExecutionResponse.model_validate(execution)

        # Cancel all pending and running node executions
        await self.db.execute(
            update(NodeExecution)
            .where(and_(
                NodeExecution.execution_id == execution_id,
                NodeExecution.status.in_([NodeExecutionStatus.PENDING, NodeExecutionStatus.RUNNING])
            ))
            .values(status=NodeExecutionStatus.CANCELLED, completed_at=datetime.utcnow())
            .execution_options(synchronize_session="fetch")
        )
        
        await self.db.commit()
        await self.db.refresh(execution)
        
        # Publish cancellation event
        await event_bus.publish(
            "workflow.execution.cancelled",
            {
                "execution_id": str(execution_id),
                "workflow_id": str(execution.workflow_id)
            }
        )
        
        return WorkflowExecutionResponse.model_validate(execution)
    
    async def list_executions(
        self,
        workflow_id: Optional[str] = None,
        status: Optional[WorkflowExecutionStatus] = None,
        skip: int = 0,
        limit: int = 100
    ) -> List[WorkflowExecutionResponse]:
        """List workflow executions with filters."""
        query = select(WorkflowExecution).options(
            selectinload(WorkflowExecution.workflow)
        )
        
        if workflow_id:
            query = query.where(WorkflowExecution.workflow_id == workflow_id)
        if status:
            query = query.where(WorkflowExecution.status == status)
        
        query = query.order_by(WorkflowExecution.created_at.desc())
        query = query.offset(skip).limit(limit)
        
        result = await self.db.execute(query)
        executions = result.scalars().all()
        
        return [WorkflowExecutionResponse.model_validate(ex) for ex in executions]
    
    async def get_execution_details(
        self,
        execution_id: uuid.UUID
    ) -> Dict[str, Any]:
        """Get detailed execution information including all node executions."""
        result = await self.db.execute(
            select(WorkflowExecution)
            .where(WorkflowExecution.id == execution_id)
            .options(
                selectinload(WorkflowExecution.workflow),
                selectinload(WorkflowExecution.node_executions),
                selectinload(WorkflowExecution.checkpoints)
            )
        )
        execution = result.scalar_one_or_none()
        
        if not execution:
            raise InvalidRequest(f"Execution {execution_id} not found")
        
        definition_version = None
        if execution.definition_version_id:
            from services.definition_versions import get_version

            version = await get_version(self.db, execution.definition_version_id)
            definition_version = version.version if version else None

        return {
            "execution": WorkflowExecutionResponse.model_validate(execution),
            "definition_version": definition_version,
            "definition": await definition_for(self.db, execution),
            "node_executions": [
                NodeExecutionResponse.model_validate(ne) 
                for ne in execution.node_executions
            ],
            "checkpoints": [
                {
                    "id": str(cp.id),
                    "type": cp.checkpoint_type,
                    "created_at": cp.created_at.isoformat(),
                    "description": cp.description
                }
                for cp in execution.checkpoints
            ]
        }
    
    async def create_trigger(
        self,
        workflow_id: uuid.UUID,
        trigger_data: WorkflowTriggerCreate
    ) -> WorkflowTrigger:
        """Create a workflow trigger."""
        trigger = WorkflowTrigger(
            workflow_id=str(workflow_id),
            **trigger_data.model_dump()
        )
        
        self.db.add(trigger)
        await self.db.commit()
        await self.db.refresh(trigger)
        
        return trigger
    
    async def create_schedule(
        self,
        workflow_id: uuid.UUID,
        schedule_data: WorkflowScheduleCreate
    ) -> WorkflowSchedule:
        """Create a workflow schedule."""
        schedule = WorkflowSchedule(
            workflow_id=str(workflow_id),
            **schedule_data.model_dump()
        )

        schedule.next_run = compute_next_run(
            schedule_data.schedule_expression,
            schedule_data.timezone,
        )

        self.db.add(schedule)
        await self.db.commit()
        await self.db.refresh(schedule)
        
        return schedule