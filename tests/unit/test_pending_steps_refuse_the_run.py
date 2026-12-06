"""A step type whose node is pending refuses the whole run before any step runs.

A node class that sets PENDING_REASON names a step that isn't built yet (Bobby's ruling on the
federation step, 6 Dec 2026: "Mark it pending"). The registry still resolves the type, so a saved
workflow that contains one gets that reason rather than "No implementation"; the registry's lists
leave it out, so nothing offers it; and the executor refuses the run before its first step, so no
earlier step acts and the run fails with the reason.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.append(str(_pathlib.Path(__file__).resolve().parent))

from unittest.mock import AsyncMock

import pytest

from events.event_bus import event_bus
from nodes.base_node import BaseNode
from nodes.executor import NodeExecutor
from nodes.models import NodeConfig, NodeInstance, NodeType, WorkflowInstance
from nodes.registry import node_registry
from services.workflow_execution import node_config_from_definition

REASON = "Pending steps aren't available yet."


class _PendingNode(BaseNode):
    PENDING_REASON = REASON

    async def execute(self, input_data, context):
        raise AssertionError("a pending step must never run")


@pytest.fixture
def pending_type():
    node_registry.register_custom_node("pendingThing", _PendingNode)
    try:
        yield "pendingThing"
    finally:
        node_registry._custom_nodes.pop("pendingThing", None)


def _instance(node_id, config, next_nodes=()):
    return NodeInstance(id=node_id, node_config=config, workflow_instance_id="wf-p",
                        next_nodes=list(next_nodes))


def test_the_registry_offers_no_pending_step(pending_type):
    assert pending_type not in node_registry.get_available_node_types()
    assert pending_type not in {n["id"] for n in node_registry.list_node_types()}
    config = node_config_from_definition({"id": "p", "type": pending_type, "parameters": {}})
    assert node_registry.resolve_node_class(config) is _PendingNode
    assert node_registry.pending_reason(config) == REASON


@pytest.mark.asyncio
async def test_a_run_with_a_pending_step_fails_before_its_first_step(pending_type, monkeypatch):
    first = NodeConfig(id="first", name="first", type=NodeType.TASK)
    pending = node_config_from_definition({"id": "later", "type": pending_type, "parameters": {}})
    workflow = WorkflowInstance(id="wf-p", template_id="t", name="pending", node_instances={
        "first": _instance("first", first, ["later"]),
        "later": _instance("later", pending),
    })
    executor = NodeExecutor()
    ran = []

    async def recording_execute_node(node_instance, workflow_instance):
        ran.append(node_instance.id)
        raise AssertionError("no step may run")

    executor.execute_node = recording_execute_node
    monkeypatch.setattr(executor.state_manager, "load_workflow_state", AsyncMock(return_value=None))
    monkeypatch.setattr(executor.state_manager, "save_workflow_state", AsyncMock())
    monkeypatch.setattr(executor.error_handler, "handle_workflow_error", AsyncMock())
    monkeypatch.setattr(event_bus, "publish", AsyncMock())

    with pytest.raises(ValueError, match=REASON):
        await executor.execute_workflow(workflow)
    assert ran == []
    assert workflow.status == "failed"
    assert REASON in workflow.status_message
