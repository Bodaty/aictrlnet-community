"""Base node class for workflow nodes."""

import asyncio
import logging
import math
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional
import time

import httpx

from .models import NodeConfig, NodeStatus, NodeInstance, NodeExecutionResult
from .capacity import run_with_deadline
from .content_refs import scrub_error
from core.phi_egress import record_phi_refusal
from .preview import PreviewStop, RUN, SIMULATE, get_preview_policy


class AdapterCallError(RuntimeError):
    """An adapter answered with an error. Carries the adapter's error_code (e.g.
    ``HTTP_503``) so a step can decide whether the failure is worth retrying."""

    def __init__(self, message: str, error_code: Optional[str] = None):
        super().__init__(message)
        self.error_code = error_code
from events.event_bus import event_bus
from adapters.registry import adapter_registry
from adapters.models import AdapterRequest


logger = logging.getLogger(__name__)


def adapter_deadline(adapter_class: Any, parameters: Optional[Dict[str, Any]], node_timeout: Any) -> int:
    """Seconds an adapter call may take in all: the step's "timeout" parameter, else the adapter
    class's DEFAULT_TIMEOUT_SECONDS (300 unless it declares one), always under the step's own cap
    (90% of it), so the call fails with its own error before the step is cut off."""
    cap = max(1, math.floor(float(node_timeout or 300) * 0.9))
    default = getattr(adapter_class, "DEFAULT_TIMEOUT_SECONDS", 300)
    wanted = (parameters or {}).get("timeout")
    try:
        seconds = float(wanted) if wanted is not None else float(default)
    except (TypeError, ValueError):
        seconds = float(default)
    return max(1, min(math.floor(seconds), cap))


# Module-level cache for dry-run interceptor (Business+ only)
_dry_run_interceptor = None
_dry_run_interceptor_checked = False


class BaseNode(ABC):
    """Base class for all workflow nodes."""

    # The engine's own start and end markers: they act on nothing, so a
    # preview runs them without asking its policy.
    preview_exempt = False

    def __init__(self, config: NodeConfig):
        self.config = config
        self.status = NodeStatus.PENDING
        self._lock = asyncio.Lock()
    
    @abstractmethod
    async def execute(
        self,
        input_data: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute the node logic. Must be implemented by subclasses."""
        pass
    
    async def run(
        self,
        instance: NodeInstance,
        workflow_variables: Dict[str, Any]
    ) -> NodeExecutionResult:
        """Run the node with full lifecycle management."""
        start_time = time.time()
        
        async with self._lock:
            try:
                # Update status
                instance.status = NodeStatus.RUNNING
                instance.started_at = datetime.utcnow()
                instance.attempt_number += 1
                
                # Check skip condition
                if self.config.skip_condition and await self._evaluate_condition(
                    self.config.skip_condition,
                    instance.input_data,
                    workflow_variables
                ):
                    instance.status = NodeStatus.SKIPPED
                    return NodeExecutionResult(
                        node_instance_id=instance.id,
                        status=NodeStatus.SKIPPED,
                        duration_ms=0,
                        next_node_ids=instance.next_nodes
                    )
                
                # Prepare context
                is_dry_run = workflow_variables.get("_is_dry_run", False)
                # The run's own context backs up the variables, which a
                # step's outputs could overwrite mid-run.
                preview = bool(workflow_variables.get("_preview") or instance.context.get("preview"))
                preview_real_steps = list(
                    workflow_variables.get("_preview_real_steps")
                    or instance.context.get("preview_real_steps")
                    or []
                )
                context = {
                    **instance.context,
                    "workflow_id": instance.workflow_instance_id,
                    "node_id": self.config.id,
                    "node_name": self.config.name,
                    "attempt": instance.attempt_number,
                    "workflow_variables": workflow_variables,
                    "is_dry_run": is_dry_run,
                    "preview": preview,
                    "preview_real_steps": preview_real_steps,
                }

                # Preview: the policy decides before the step acts. A stop
                # ends the whole run (the executor records it).
                if preview and not self.preview_exempt:
                    policy = get_preview_policy()
                    effective_type = self._effective_type()
                    decision = policy.classify(effective_type, self.config, preview_real_steps)
                    if decision == SIMULATE:
                        simulated = {
                            **policy.simulate(effective_type, self.config, instance.input_data),
                            "_preview": True,
                        }
                        instance.output_data = simulated
                        instance.status = NodeStatus.COMPLETED
                        instance.completed_at = datetime.utcnow()
                        instance.duration_ms = (time.time() - start_time) * 1000
                        return NodeExecutionResult(
                            node_instance_id=instance.id,
                            status=NodeStatus.COMPLETED,
                            output_data=simulated,
                            duration_ms=instance.duration_ms,
                            next_node_ids=instance.next_nodes
                        )
                    if decision != RUN:
                        raise PreviewStop(
                            self.config.id,
                            "stopped_before_" + effective_type,
                            {"node_name": self.config.name},
                        )

                # Dry-run interception (Business+ feature, import cached at module level)
                if is_dry_run:
                    global _dry_run_interceptor, _dry_run_interceptor_checked
                    if not _dry_run_interceptor_checked:
                        try:
                            from aictrlnet_business.services.dry_run_interceptor import should_intercept, simulate_node
                            _dry_run_interceptor = (should_intercept, simulate_node)
                        except ImportError:
                            _dry_run_interceptor = None
                        _dry_run_interceptor_checked = True

                    if _dry_run_interceptor:
                        should_intercept_fn, simulate_node_fn = _dry_run_interceptor
                        effective_type = self._effective_type()
                        if should_intercept_fn(effective_type, self.config):
                            logger.info(f"DRY-RUN INTERCEPTED node {self.config.id} (effective_type={effective_type})")
                            simulated = simulate_node_fn(effective_type, self.config, instance.input_data)
                            instance.output_data = simulated
                            instance.status = NodeStatus.COMPLETED
                            instance.completed_at = datetime.utcnow()
                            instance.duration_ms = (time.time() - start_time) * 1000
                            return NodeExecutionResult(
                                node_instance_id=instance.id,
                                status=NodeStatus.COMPLETED,
                                output_data=simulated,
                                duration_ms=instance.duration_ms,
                                next_node_ids=instance.next_nodes
                            )

                # Execute with timeout; time spent waiting for a reader's
                # capacity (nodes.capacity) does not count toward it.
                output_data = await run_with_deadline(
                    self.execute(instance.input_data, context),
                    self.config.timeout_seconds,
                )

                if not isinstance(output_data, dict):
                    raise TypeError(
                        f"{type(self).__name__}.execute() must return "
                        f"Dict[str, Any], got {type(output_data).__name__}. "
                        f"See BaseNode.execute() contract."
                    )

                # Update instance
                instance.output_data = output_data
                instance.status = NodeStatus.COMPLETED
                instance.completed_at = datetime.utcnow()
                instance.duration_ms = (time.time() - start_time) * 1000
                
                # Determine next nodes
                next_node_ids = await self._determine_next_nodes(
                    instance,
                    workflow_variables
                )
                
                # Publish completion event
                await event_bus.publish(
                    "node.completed",
                    {
                        "node_id": self.config.id,
                        "node_name": self.config.name,
                        "node_type": self.config.type.value,
                        "workflow_id": instance.workflow_instance_id,
                        "duration_ms": instance.duration_ms
                    },
                    source_id=self.config.id,
                    source_type="node"
                )
                
                return NodeExecutionResult(
                    node_instance_id=instance.id,
                    status=NodeStatus.COMPLETED,
                    output_data=output_data,
                    duration_ms=instance.duration_ms,
                    next_node_ids=next_node_ids
                )
                
            except PreviewStop:
                raise

            except asyncio.TimeoutError:
                error = f"Node execution timed out after {self.config.timeout_seconds}s"
                return await self._handle_error(instance, error, start_time)
                
            except Exception as e:
                # In a phi workflow the message may quote document content.
                workflow_phi = bool((instance.context or {}).get("workflow_phi"))
                await record_phi_refusal(
                    e, tenant_id=(instance.context or {}).get("tenant_id"),
                    user_id=(instance.context or {}).get("user_id"), where=f"node:{self.config.id}",
                )
                return await self._handle_error(
                    instance, scrub_error(str(e), workflow_phi, type(e).__name__), start_time
                )
    
    def _effective_type(self) -> str:
        """custom_node_type takes priority over the enum type."""
        effective_type = self.config.parameters.get("custom_node_type") if (
            hasattr(self.config, 'parameters') and isinstance(self.config.parameters, dict)
        ) else None
        if not effective_type:
            effective_type = self.config.type.value if hasattr(self.config.type, 'value') else str(self.config.type)
        return effective_type

    async def _handle_error(
        self,
        instance: NodeInstance,
        error: str,
        start_time: float
    ) -> NodeExecutionResult:
        """Handle node execution error."""
        instance.status = NodeStatus.FAILED
        instance.last_error = error
        instance.completed_at = datetime.utcnow()
        instance.duration_ms = (time.time() - start_time) * 1000
        
        logger.error(f"Node {self.config.name} failed: {error}")
        
        # Publish error event
        await event_bus.publish(
            "node.failed",
            {
                "node_id": self.config.id,
                "node_name": self.config.name,
                "node_type": self.config.type.value,
                "workflow_id": instance.workflow_instance_id,
                "error": error,
                "attempt": instance.attempt_number
            },
            source_id=self.config.id,
            source_type="node"
        )
        
        # Check if retry is needed
        if instance.attempt_number < self.config.retry_count:
            instance.status = NodeStatus.PENDING  # Will be retried
            return NodeExecutionResult(
                node_instance_id=instance.id,
                status=NodeStatus.PENDING,
                error=error,
                duration_ms=instance.duration_ms,
                next_node_ids=[]  # Don't proceed until retry
            )
        
        # Check for error handler
        next_nodes = []
        if self.config.error_handler_node_id:
            next_nodes = [self.config.error_handler_node_id]
        
        return NodeExecutionResult(
            node_instance_id=instance.id,
            status=NodeStatus.FAILED,
            error=error,
            duration_ms=instance.duration_ms,
            next_node_ids=next_nodes
        )
    
    async def _determine_next_nodes(
        self,
        instance: NodeInstance,
        workflow_variables: Dict[str, Any]
    ) -> List[str]:
        """Determine which nodes to execute next."""
        # For decision nodes, evaluate conditions
        if self.config.type == "decision":
            # This would be implemented in DecisionNode subclass
            pass
        
        # Default: return all next nodes
        return instance.next_nodes
    
    async def _evaluate_condition(
        self,
        condition: str,
        data: Dict[str, Any],
        variables: Dict[str, Any]
    ) -> bool:
        """Evaluate a condition expression."""
        # Simple evaluation (in production, use a safe expression evaluator)
        try:
            # Create evaluation context
            context = {
                **data,
                **variables,
                "true": True,
                "false": False,
                "null": None
            }
            
            # Safe restricted evaluator — eval() here was a sandbox escape
            # (().__class__.__bases__[0].__subclasses__() → RCE).
            from core.safe_eval import safe_eval
            result = safe_eval(condition, context)
            return bool(result)
            
        except Exception as e:
            logger.error(f"Failed to evaluate condition '{condition}': {str(e)}")
            return False
    
    async def call_adapter(
        self,
        adapter_id: str,
        capability: str,
        parameters: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
        credentials: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Helper method to call an adapter.

        Builds a real ``AdapterConfig`` with resolved credentials and runs the
        full adapter lifecycle (instantiate -> start -> request -> shutdown),
        mirroring ai_process_node. The previous implementation passed an empty
        ``{}`` config — which both broke construction (adapters expect an
        AdapterConfig) and left the adapter unauthenticated/uninitialised, so a
        credentialed engine like Perplexity could never run. Credentials come
        from the UI-configured adapter row (``resolve_adapter_credentials``); the
        adapter itself falls back to its env key (e.g. PERPLEXITY_API_KEY) when
        none is stored. Per-org tenant-scoped credential resolution lands in B2.
        """
        from adapters.models import AdapterConfig, AdapterCategory
        from core import ai_budget
        from core.platform_shared_rows import PLATFORM_KEY
        from nodes.template_utils import pays_a_model_provider, resolve_adapter_credentials

        adapter_class = adapter_registry.get_adapter_class(adapter_id)
        if not adapter_class:
            raise ValueError(f"Adapter {adapter_id} not found")

        # Credentials resolve by the adapter's declared auth type (resolve_adapter_credentials):
        #   api_key (default) → tenant-scoped UserAdapterConfig, UNCHANGED (org key → shared
        #     free-tier key → adapter env fallback); never raises.
        #   oauth2 → per-user OAuth token, run-as-owner fallback for unattended runs.
        # All scope inputs come from the execution context the workflow runtime threads in.
        tenant_id = (context or {}).get("tenant_id")
        user_id = (context or {}).get("user_id")
        owner_id = (context or {}).get("workflow_owner_id") or (context or {}).get("owner_id")
        if credentials is None:
            # Callers that already resolved credentials under a stricter scope
            # (e.g. the adapter-node send fallback, which is user-owned-row-only)
            # pass them in so the send uses the row that justified it.
            credentials = await resolve_adapter_credentials(
                adapter_id, adapter_class, tenant_id=tenant_id, user_id=user_id, owner_id=owner_id
            ) or {}

        # A paid model call on the platform's key (none saved, so the adapter's environment key, or a
        # 'system' row marked PLATFORM_KEY) counts against the tenant's daily AI budget, as the AI
        # step's does; a tenant's own key pays for itself.
        platform_paid = bool(tenant_id) and pays_a_model_provider(adapter_id) and (
            not credentials or bool(credentials.get(PLATFORM_KEY)))
        if platform_paid:
            await ai_budget.check_budget(tenant_id)

        # One deadline for the whole call (start, which may test the connection, and the request):
        # httpx's own timeout is per phase, so a slow server could otherwise hold the step until
        # its cap (Beast's ledger ingest, 13 Dec 2026).
        deadline = adapter_deadline(adapter_class, self.config.parameters, self.config.timeout_seconds)
        adapter_config = AdapterConfig(
            name=adapter_id,
            category=AdapterCategory.AI,
            description=f"Adapter for {capability}",
            api_key=credentials.get("api_key"),
            credentials=credentials,
            timeout_seconds=deadline,
        )
        adapter = adapter_class(adapter_config)

        try:
            async with asyncio.timeout(deadline):
                await adapter.start()
                # The run's identity reaches the adapter here, from the runtime's
                # context, so a tenant-scoped adapter never takes its tenant from a
                # capability parameter a workflow definition could set.
                run_context = {
                    key: (context or {}).get(key)
                    for key in ("tenant_id", "user_id", "execution_id", "workflow_id")
                    if (context or {}).get(key) is not None
                }
                run_context["node_id"] = self.config.id
                request = AdapterRequest(
                    capability=capability, parameters=parameters, user_id=user_id,
                    context=run_context,
                )
                response = await adapter.handle_request(request)
        except (TimeoutError, httpx.TimeoutException) as e:
            # A step retries this only when it lists TIMEOUT: a timed-out write may have gone out.
            raise AdapterCallError(f"{adapter_id}/{capability} timed out after {deadline}s", "TIMEOUT") from e
        finally:
            try:
                await adapter.shutdown()
            except Exception:
                pass

        # Outside the deadline: an answer the platform paid for is always charged to the tenant.
        if platform_paid:
            await ai_budget.record_platform_spend(
                tenant_id, ai_budget.call_cost_usd(adapter_id, request, response))

        if response.status == "error":
            raise AdapterCallError(f"Adapter error: {response.error}", response.error_code)

        return response.data
    
    def get_info(self) -> Dict[str, Any]:
        """Get node information."""
        return {
            "id": self.config.id,
            "name": self.config.name,
            "type": self.config.type.value,
            "description": self.config.description,
            "parameters": self.config.parameters,
            "inputs": self.config.inputs,
            "outputs": self.config.outputs,
            "required_edition": self.config.required_edition
        }