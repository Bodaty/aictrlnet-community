"""Node executor for running workflow nodes."""

import asyncio
import logging
from typing import Awaitable, Callable, Dict, List, Any, Optional, Set
from datetime import datetime
import time

from .models import (
    ExecutionHandedOff,
    NodeInstance, NodeStatus, NodeExecutionRequest,
    NodeExecutionResult, WorkflowInstance
)
from .implementations.decision_node import DecisionNode
from .state_manager import NodeStateManager, state_manager as default_state_manager
from .error_handler import NodeErrorHandler, node_error_handler as default_error_handler
from .content_refs import scrub_error
from core.phi_egress import PHI_REFUSAL_STORED, is_phi_refusal, record_phi_refusal
from .preview import PreviewStop
from events.event_bus import event_bus

# AI Control Spectrum — autonomy gate hook. Community default is the no-op;
# Business's edition_nodes.py swaps in RuntimeAutonomyGate via
# NodeExecutor.set_autonomy_gate() at startup.
from services.autonomy_resolver import NoopAutonomyGate


logger = logging.getLogger(__name__)


class NodeExecutor:
    """Executor for running nodes in workflows."""

    # Class-level autonomy gate. Swappable via `set_autonomy_gate()` from the
    # edition plugin hook. Default = no-op (Community).
    _autonomy_gate: Any = NoopAutonomyGate()

    @classmethod
    def set_autonomy_gate(cls, gate: Any) -> None:
        """Register the autonomy gate implementation.

        Called from `nodes/edition_nodes.py::register_edition_nodes` in
        Business to install `RuntimeAutonomyGate`. Safe to call multiple
        times (last one wins).
        """
        cls._autonomy_gate = gate

    def __init__(
        self,
        max_parallel_nodes: int = 10,
        state_manager: Optional[NodeStateManager] = None,
        error_handler: Optional[NodeErrorHandler] = None
    ):
        self.max_parallel_nodes = max_parallel_nodes
        self._execution_semaphore = asyncio.Semaphore(max_parallel_nodes)
        self._running_nodes: Set[str] = set()
        self._lock = asyncio.Lock()

        # Use provided managers or defaults
        self.state_manager = state_manager or default_state_manager
        self.error_handler = error_handler or default_error_handler
    
    async def execute_workflow(
        self,
        workflow_instance: WorkflowInstance,
        is_cancelled: Optional[Callable[[], Awaitable[bool]]] = None,
        between_batches: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> WorkflowInstance:
        """Execute an entire workflow.

        ``is_cancelled`` reports whether the run was cancelled. It is checked
        between batches, and nodes find it in their context so long-running
        ones (loops) can stop between items.

        ``between_batches`` is awaited after each batch of parallel nodes
        finishes, while no node is running: the caller ends the transaction
        on the session the nodes share, so a read a node left open does not
        hold a connection through a later step that waits on a person.
        """
        start_time = time.time()
        if is_cancelled is not None:
            for node_instance in workflow_instance.node_instances.values():
                node_instance.context["is_cancelled"] = is_cancelled

        try:
            # A step whose node is pending refuses the run before any step acts.
            self._refuse_pending_steps(workflow_instance)

            # Load previous state if resuming
            previous_state = await self.state_manager.load_workflow_state(workflow_instance)
            if previous_state and workflow_instance.status == "resuming":
                logger.info(f"Resuming workflow {workflow_instance.id} from previous state")
                workflow_instance.variables.update(previous_state.get("variables", {}))
            
            # Update workflow status
            workflow_instance.status = "running"
            workflow_instance.started_at = datetime.utcnow()
            
            # Save initial workflow state
            await self.state_manager.save_workflow_state(
                workflow_instance,
                {
                    "status": "running",
                    "started_at": workflow_instance.started_at.isoformat(),
                    "variables": workflow_instance.variables
                }
            )
            
            # Publish workflow start event
            await event_bus.publish(
                "workflow.started",
                {
                    "workflow_id": workflow_instance.id,
                    "template_id": workflow_instance.template_id,
                    "name": workflow_instance.name
                },
                source_id=workflow_instance.id,
                source_type="workflow"
            )
            
            # Find start nodes
            start_nodes = self._find_start_nodes(workflow_instance)
            if not start_nodes:
                raise ValueError("No start nodes found in workflow")
            
            # Execute workflow. A preview stop ends the run here, cleanly:
            # it completes with the stop recorded.
            try:
                await self._execute_from_nodes(
                    workflow_instance,
                    start_nodes,
                    workflow_instance.input_data,
                    is_cancelled=is_cancelled,
                    between_batches=between_batches,
                )
            except PreviewStop as stop:
                logger.info(f"Preview of workflow {workflow_instance.id} stopped before {stop.node_id}: {stop.reason}")
                workflow_instance.metadata["preview_stopped"] = stop.as_record()

            if is_cancelled is not None and await is_cancelled():
                await self.cancel_workflow(workflow_instance)
                return workflow_instance

            # Collect output from end nodes
            output_data = self._collect_workflow_output(workflow_instance)
            workflow_instance.output_data = output_data
            
            # Update workflow status
            workflow_instance.status = "completed"
            workflow_instance.completed_at = datetime.utcnow()
            workflow_instance.duration_ms = (time.time() - start_time) * 1000
            
            # Save final workflow state
            await self.state_manager.save_workflow_state(
                workflow_instance,
                {
                    "status": "completed",
                    "completed_at": workflow_instance.completed_at.isoformat(),
                    "duration_ms": workflow_instance.duration_ms,
                    "output_data": output_data
                }
            )
            
            # Publish completion event
            await event_bus.publish(
                "workflow.completed",
                {
                    "workflow_id": workflow_instance.id,
                    "duration_ms": workflow_instance.duration_ms,
                    "nodes_executed": len(workflow_instance.node_instances)
                },
                source_id=workflow_instance.id,
                source_type="workflow"
            )
            
            return workflow_instance
            
        except Exception as e:
            if is_cancelled is not None and await is_cancelled():
                await self.cancel_workflow(workflow_instance)
                raise

            # Handle workflow failure with error handler
            await self.error_handler.handle_workflow_error(
                e, workflow_instance
            )
            
            await record_phi_refusal(e, tenant_id=None, user_id=workflow_instance.user_id,
                                     where=f"workflow:{workflow_instance.id}")
            failure_text = PHI_REFUSAL_STORED if is_phi_refusal(e) else str(e)
            workflow_instance.status = "failed"
            workflow_instance.status_message = failure_text
            workflow_instance.completed_at = datetime.utcnow()
            workflow_instance.duration_ms = (time.time() - start_time) * 1000
            
            await event_bus.publish(
                "workflow.failed",
                {
                    "workflow_id": workflow_instance.id,
                    "error": failure_text
                },
                source_id=workflow_instance.id,
                source_type="workflow"
            )
            
            raise
    
    @staticmethod
    def _refuse_pending_steps(workflow_instance: WorkflowInstance) -> None:
        for node_instance in workflow_instance.node_instances.values():
            reason = node_registry.pending_reason(node_instance.node_config)
            if reason:
                name = node_instance.node_config.name or node_instance.id
                raise ValueError(f"Step '{name}' can't run: {reason}")

    async def _persist_node_execution_status(
        self,
        node_instance: NodeInstance,
        *,
        status: str,
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
        inputs: Optional[Dict[str, Any]] = None,
        outputs: Optional[Dict[str, Any]] = None,
        error_details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist NodeExecution row updates from inside the in-memory executor.

        Opens its own session via get_session_maker() because asyncio.gather
        runs nodes in parallel and SQLAlchemy AsyncSession is not safe to
        share across coroutines. Failures are logged and swallowed so the
        in-memory executor never blocks on a DB write.

        Status string is written to the row's enum column directly;
        NodeExecutionStatus accepts the string values 'running'/'completed'/
        'failed' that we use here.
        """
        execution_id = node_instance.context.get("workflow_instance_id")
        tenant_id = node_instance.context.get("tenant_id")
        if not execution_id:
            return
        try:
            from core.database import bind_session_tenant, get_session_maker
            from models.workflow_execution import NodeExecution
            from sqlalchemy import select
            session_maker = get_session_maker()
            async with session_maker() as db:
                if tenant_id:
                    bind_session_tenant(db, tenant_id)
                row = (await db.execute(
                    select(NodeExecution).where(
                        NodeExecution.execution_id == execution_id,
                        NodeExecution.node_id == node_instance.id,
                    )
                )).scalar_one_or_none()
                if not row:
                    return
                from models.workflow_execution import NodeExecutionStatus
                try:
                    row.status = NodeExecutionStatus(status)
                except ValueError:
                    # Unknown executor status — fall back to FAILED so the row
                    # never sits in a half-updated state with a bogus enum.
                    row.status = NodeExecutionStatus.FAILED
                if started_at is not None:
                    row.started_at = started_at
                if completed_at is not None:
                    row.completed_at = completed_at
                    if row.started_at:
                        row.duration_ms = int(
                            (completed_at - row.started_at).total_seconds() * 1000
                        )
                if inputs is not None:
                    row.inputs = inputs
                if outputs is not None:
                    row.outputs = outputs
                if error_details is not None:
                    row.error_details = error_details
                await db.commit()
        except Exception as exc:
            logger.warning(
                "NodeExecution persistence failed for %s: %s",
                node_instance.id,
                exc,
            )

    async def execute_node(
        self,
        node_instance: NodeInstance,
        workflow_instance: WorkflowInstance
    ) -> NodeExecutionResult:
        """Execute a single node."""
        async with self._execution_semaphore:
            # Check if node is already running
            async with self._lock:
                if node_instance.id in self._running_nodes:
                    logger.warning(f"Node {node_instance.id} is already running")
                    return NodeExecutionResult(
                        node_instance_id=node_instance.id,
                        status=NodeStatus.RUNNING,
                        error="Node is already running"
                    )

                self._running_nodes.add(node_instance.id)

            try:
                # Load previous node state if exists
                previous_state = await self.state_manager.load_node_state(
                    node_instance, workflow_instance.id
                )
                if previous_state and node_instance.status == NodeStatus.PENDING:
                    logger.info(f"Loading previous state for node {node_instance.id}")
                    node_instance.state_data = previous_state

                # Update node status
                node_instance.status = NodeStatus.RUNNING
                node_instance.started_at = datetime.utcnow()

                # Persist RUNNING state to the NodeExecution DB row so callers
                # querying execution status see real progression instead of a
                # row stuck at PENDING for the lifetime of the run.
                await self._persist_node_execution_status(
                    node_instance,
                    status="running",
                    started_at=node_instance.started_at,
                    inputs=node_instance.input_data,
                )

                # Save node running state
                await self.state_manager.save_node_state(
                    node_instance,
                    {
                        "status": "running",
                        "started_at": node_instance.started_at.isoformat(),
                        "input_data": node_instance.input_data
                    },
                    workflow_instance.id
                )
                
                # AI Control Spectrum — autonomy gate check.
                # May pause for approval (synthesized ApprovalRequest) or
                # raise RuntimeError on rejection. No-op in Community.
                # We pass node_instance.context (populated by
                # WorkflowExecutionService with db, tenant_id, user_id,
                # workflow_id, is_dry_run, autonomy) so the gate has
                # everything it needs without reaching into other globals.
                try:
                    gate_context = dict(node_instance.context or {})
                    # Thread the workflow-level dry-run flag if it lives
                    # on variables rather than on node context.
                    if "is_dry_run" not in gate_context:
                        gate_context["is_dry_run"] = workflow_instance.variables.get(
                            "_is_dry_run", False
                        )
                    await self._autonomy_gate.check(
                        node_instance,
                        workflow_instance,
                        gate_context,
                    )
                    # Propagate any context additions (e.g. recent_approval_at)
                    # back onto the node so subsequent nodes in the same
                    # execution can see them.
                    node_instance.context.update(gate_context)
                except PreviewStop:
                    raise
                except RuntimeError as gate_error:
                    logger.warning(
                        "Autonomy gate blocked node %s: %s",
                        node_instance.id,
                        gate_error,
                    )
                    await self._persist_node_execution_status(
                        node_instance,
                        status="failed",
                        completed_at=datetime.utcnow(),
                        error_details={"error": str(gate_error), "source": "autonomy_gate"},
                    )
                    return await self.error_handler.handle_node_error(
                        gate_error, node_instance, workflow_instance
                    )

                # Create node from config
                node = node_registry.create_node(node_instance.node_config)

                # Run the node with error handling
                try:
                    result = await node.run(
                        node_instance,
                        workflow_instance.variables
                    )
                except PreviewStop:
                    raise
                except Exception as node_error:
                    # Handle node execution error
                    result = await self.error_handler.handle_node_error(
                        node_error, node_instance, workflow_instance
                    )

                # Save node completion state
                await self.state_manager.save_node_state(
                    node_instance,
                    {
                        "status": result.status.value if hasattr(result.status, 'value') else str(result.status),
                        "completed_at": datetime.utcnow().isoformat(),
                        "output_data": node_instance.output_data,
                        "result": result.dict() if hasattr(result, 'dict') else str(result)
                    },
                    workflow_instance.id
                )

                # Persist terminal-or-retry state to the NodeExecution DB row.
                # Mirrors the logical status of the in-memory NodeInstance so
                # callers querying the row don't see PENDING after the node
                # actually ran. Retry case (PENDING return) leaves the row
                # status unchanged so the next attempt can flip it back to
                # 'running'; everything else is recorded.
                final_status_obj = getattr(result, "status", None)
                final_status_str = (
                    final_status_obj.value
                    if hasattr(final_status_obj, "value")
                    else str(final_status_obj or "")
                ).lower()
                if final_status_str == "failed" and await self._run_cancelled(node_instance):
                    final_status_str = "cancelled"
                if final_status_str and final_status_str != "pending":
                    persist_kwargs = {
                        "status": final_status_str,
                        "completed_at": datetime.utcnow(),
                        "outputs": node_instance.output_data,
                    }
                    err = getattr(result, "error", None)
                    if err:
                        persist_kwargs["error_details"] = {"error": str(err)}
                    await self._persist_node_execution_status(
                        node_instance, **persist_kwargs
                    )

                # Update workflow variables if needed
                if hasattr(node_instance, 'config') and hasattr(node_instance.config, 'outputs'):
                    for output_var in node_instance.config.outputs:
                        if output_var in node_instance.output_data:
                            workflow_instance.variables[output_var] = (
                                node_instance.output_data[output_var]
                            )

                return result

            except PreviewStop as stop:
                # Never retried and never a failure: the step is skipped and
                # the stop travels up to end the run.
                node_instance.status = NodeStatus.SKIPPED
                node_instance.completed_at = datetime.utcnow()
                await self._persist_node_execution_status(
                    node_instance,
                    status="skipped",
                    completed_at=node_instance.completed_at,
                    outputs={"_preview_stopped": {"reason": stop.reason, "detail": stop.detail}},
                )
                raise

            except Exception as e:
                # Handle unexpected errors
                await record_phi_refusal(
                    e, tenant_id=(node_instance.context or {}).get("tenant_id"),
                    user_id=(node_instance.context or {}).get("user_id"), where=f"node:{node_instance.id}",
                )
                error_text = scrub_error(
                    str(e), bool((node_instance.context or {}).get("workflow_phi")), type(e).__name__
                )
                logger.error(f"Unexpected error in node {node_instance.id}: {error_text}")
                await self._persist_node_execution_status(
                    node_instance,
                    status="failed",
                    completed_at=datetime.utcnow(),
                    error_details={"error": error_text, "source": "executor_unexpected"},
                )
                return await self.error_handler.handle_node_error(
                    e, node_instance, workflow_instance
                )
                
            finally:
                # Remove from running nodes
                async with self._lock:
                    self._running_nodes.discard(node_instance.id)
    
    async def _run_cancelled(self, node_instance: NodeInstance) -> bool:
        is_cancelled = node_instance.context.get("is_cancelled")
        return is_cancelled is not None and await is_cancelled()

    async def _execute_from_nodes(
        self,
        workflow_instance: WorkflowInstance,
        node_ids: List[str],
        initial_data: Dict[str, Any],
        is_cancelled: Optional[Callable[[], Awaitable[bool]]] = None,
        between_batches: Optional[Callable[[], Awaitable[None]]] = None,
    ):
        """Execute workflow starting from given nodes."""
        # Queue of nodes to execute
        execution_queue = asyncio.Queue()
        
        # Add initial nodes to queue
        for node_id in node_ids:
            await execution_queue.put((node_id, initial_data))
        
        # Track completed nodes
        completed_nodes = set()
        
        # Process nodes
        while not execution_queue.empty():
            if is_cancelled is not None and await is_cancelled():
                logger.info(f"Workflow {workflow_instance.id} was cancelled; not starting further nodes")
                return

            # Get batch of nodes to execute in parallel
            batch = []
            batch_size = min(self.max_parallel_nodes, execution_queue.qsize())
            
            for _ in range(batch_size):
                try:
                    node_id, input_data = execution_queue.get_nowait()

                    # Skip if already completed
                    if node_id in completed_nodes:
                        continue

                    node_instance = workflow_instance.node_instances.get(node_id)
                    if node_instance is None:
                        continue

                    # Rehydrated-completed branch: workflow_execution.py
                    # populates COMPLETED status + input_data + output_data
                    # on resume from the persisted node_executions rows.
                    # Skip execution and fan the accumulated payload out to
                    # downstream nodes, using the same `{**input, **output}`
                    # shape the live executor emits at the post-execute
                    # accumulation point below.
                    if node_instance.status == NodeStatus.COMPLETED:
                        completed_nodes.add(node_id)
                        accumulated = {
                            **node_instance.input_data,
                            **node_instance.output_data,
                        }
                        node_class = node_registry.resolve_node_class(
                            node_instance.node_config
                        )
                        if node_class is not None and issubclass(
                            node_class, DecisionNode
                        ):
                            rehydrated_next_nodes = await node_class(
                                node_instance.node_config
                            )._determine_next_nodes(
                                node_instance, workflow_instance.variables
                            )
                        else:
                            rehydrated_next_nodes = node_instance.next_nodes
                        for next_node_id in rehydrated_next_nodes:
                            if next_node_id not in completed_nodes:
                                await execution_queue.put(
                                    (next_node_id, accumulated)
                                )
                        continue

                    node_instance.input_data = input_data
                    batch.append(node_instance)

                except asyncio.QueueEmpty:
                    break
            
            if not batch:
                continue
            
            # Execute batch in parallel
            tasks = [
                self.execute_node(node_instance, workflow_instance)
                for node_instance in batch
            ]
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            if between_batches is not None:
                await between_batches()

            # A preview stop in any step of the batch ends the run: no step
            # after it starts, on any branch. A hand-off still wins.
            for result in results:
                if isinstance(result, ExecutionHandedOff):
                    raise result
            for result in results:
                if isinstance(result, PreviewStop):
                    raise result

            # Process results
            for i, result in enumerate(results):
                node_instance = batch[i]

                if isinstance(result, ExecutionHandedOff):
                    raise result

                if isinstance(result, Exception):
                    logger.error(f"Node {node_instance.id} failed with exception: {result}")
                    continue

                # Mark as completed
                completed_nodes.add(node_instance.id)

                # Add next nodes to queue. A step skipped by its skip_condition
                # hands its input on, the way a completed step does.
                if result.status in (NodeStatus.COMPLETED, NodeStatus.SKIPPED):
                    for next_node_id in result.next_node_ids:
                        if next_node_id not in completed_nodes:
                            # Accumulate data: merge input with output so
                            # downstream nodes see all upstream data.
                            # Output keys take priority over input keys.
                            accumulated = {
                                **node_instance.input_data,
                                **node_instance.output_data,
                            }
                            await execution_queue.put(
                                (next_node_id, accumulated)
                            )
                
                # Handle retry
                elif result.status == NodeStatus.PENDING and node_instance.attempt_number < node_instance.node_config.retry_count:
                    # Wait before retry
                    await asyncio.sleep(node_instance.node_config.retry_delay_seconds)
                    await execution_queue.put(
                        (node_instance.id, node_instance.input_data)
                    )
    
    def _find_start_nodes(self, workflow_instance: WorkflowInstance) -> List[str]:
        """Find start nodes in the workflow."""
        start_nodes = []
        
        for node_id, node_instance in workflow_instance.node_instances.items():
            if node_instance.node_config.type == "start":
                start_nodes.append(node_id)
            elif not node_instance.previous_nodes:
                # Nodes with no predecessors can also be start nodes
                start_nodes.append(node_id)
        
        return start_nodes
    
    def _collect_workflow_output(self, workflow_instance: WorkflowInstance) -> Dict[str, Any]:
        """Collect output from end nodes."""
        output_data = {}
        
        for node_instance in workflow_instance.node_instances.values():
            if node_instance.node_config.type == "end" and node_instance.status == NodeStatus.COMPLETED:
                # Merge output from end nodes
                output_data.update(node_instance.output_data)
        
        # If no end nodes, use workflow variables as output
        if not output_data:
            output_data = workflow_instance.variables.copy()
        
        return output_data
    
    async def cancel_workflow(self, workflow_instance: WorkflowInstance):
        """Cancel a running workflow."""
        workflow_instance.status = "cancelled"
        workflow_instance.status_message = "Workflow cancelled by user"
        
        # Cancel all pending/running nodes
        for node_instance in workflow_instance.node_instances.values():
            if node_instance.status in [NodeStatus.PENDING, NodeStatus.RUNNING]:
                node_instance.status = NodeStatus.CANCELLED
        
        # Save cancellation state
        await self.state_manager.save_workflow_state(
            workflow_instance,
            {
                "status": "cancelled",
                "cancelled_at": datetime.utcnow().isoformat(),
                "cancelled_nodes": [
                    node.id for node in workflow_instance.node_instances.values()
                    if node.status == NodeStatus.CANCELLED
                ]
            }
        )
        
        await event_bus.publish(
            "workflow.cancelled",
            {"workflow_id": workflow_instance.id},
            source_id=workflow_instance.id,
            source_type="workflow"
        )
    
    async def pause_workflow(self, workflow_instance: WorkflowInstance) -> str:
        """Pause a running workflow and create checkpoint."""
        workflow_instance.status = "paused"
        workflow_instance.status_message = "Workflow paused by user"
        
        # Create checkpoint
        checkpoint_id = await self.state_manager.checkpoint_workflow(workflow_instance)
        
        # Save pause state
        await self.state_manager.save_workflow_state(
            workflow_instance,
            {
                "status": "paused",
                "paused_at": datetime.utcnow().isoformat(),
                "checkpoint_id": checkpoint_id
            }
        )
        
        await event_bus.publish(
            "workflow.paused",
            {
                "workflow_id": workflow_instance.id,
                "checkpoint_id": checkpoint_id
            },
            source_id=workflow_instance.id,
            source_type="workflow"
        )
        
        return checkpoint_id
    
    async def resume_workflow(
        self,
        workflow_instance: WorkflowInstance,
        checkpoint_id: Optional[str] = None
    ) -> WorkflowInstance:
        """Resume a paused workflow from checkpoint."""
        # Restore from checkpoint if provided
        if checkpoint_id:
            restored = await self.state_manager.restore_checkpoint(
                workflow_instance, checkpoint_id
            )
            if not restored:
                raise ValueError(f"Failed to restore checkpoint {checkpoint_id}")
        
        # Mark as resuming
        workflow_instance.status = "resuming"
        
        # Execute workflow (will handle resuming state)
        return await self.execute_workflow(workflow_instance)
    
    async def get_workflow_progress(
        self,
        workflow_instance: WorkflowInstance
    ) -> Dict[str, Any]:
        """Get current progress of workflow execution."""
        total_nodes = len(workflow_instance.node_instances)
        completed_nodes = sum(
            1 for node in workflow_instance.node_instances.values()
            if node.status == NodeStatus.COMPLETED
        )
        running_nodes = sum(
            1 for node in workflow_instance.node_instances.values()
            if node.status == NodeStatus.RUNNING
        )
        failed_nodes = sum(
            1 for node in workflow_instance.node_instances.values()
            if node.status == NodeStatus.FAILED
        )
        
        progress = {
            "workflow_id": workflow_instance.id,
            "status": workflow_instance.status,
            "total_nodes": total_nodes,
            "completed_nodes": completed_nodes,
            "running_nodes": running_nodes,
            "failed_nodes": failed_nodes,
            "progress_percentage": (completed_nodes / total_nodes * 100) if total_nodes > 0 else 0,
            "current_nodes": [
                {
                    "id": node.id,
                    "type": node.node_config.type,
                    "status": node.status.value if hasattr(node.status, 'value') else str(node.status)
                }
                for node in workflow_instance.node_instances.values()
                if node.status == NodeStatus.RUNNING
            ]
        }
        
        return progress


# Imported after NodeExecutor exists: importing the registry runs the edition node
# hook, whose nodes import NodeExecutor from this module. Imported at the top, an
# executor-first import left those nodes unregistered (a circular import).
from .registry import node_registry  # noqa: E402
