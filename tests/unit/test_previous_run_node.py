"""previousRun: a step reads named fields of its own workflow's previous finished run.

History (12 Dec 2026, platform gap G187): a health probe on Beast had to email when the practice's
server went down and again when it came back, not on every failing run. No step could see what
the workflow's previous run found: workflow variables last one run, and the solution watchdog's
memory lives only inside solutionWatchdog. previousRun gives a decision step "was" next to "is".

The database side (same tenant, same workflow, finished runs only, previews and dry runs left
out) is covered against Postgres in editions/business/tests/integration/test_previous_run_node.py.
"""

from datetime import datetime

import pytest

import nodes.implementations.previous_run_node as prn
from nodes.implementations.previous_run_node import PreviousRunNode, pick
from nodes.models import NodeConfig, NodeType

CONTEXT = {"tenant_id": "t1", "workflow_definition_id": "wf-1", "workflow_instance_id": "run-now"}


def _node(**parameters):
    return PreviousRunNode(NodeConfig(id="was", name="was", type=NodeType.TASK, parameters=parameters))


def test_pick_reads_nested_paths_and_answers_none_for_a_missing_one():
    output = {"health": {"healthy": False, "status_code": 503}, "items": [{"id": "a"}]}
    assert pick(output, {"was_healthy": "health.healthy", "code": "health.status_code",
                         "first": "items.0.id", "gone": "health.nope", "deep": "health.healthy.x"}) == {
        "was_healthy": False, "code": 503, "first": "a", "gone": None, "deep": None}
    assert pick(None, {"was_healthy": "health.healthy"}) == {"was_healthy": None}


@pytest.mark.asyncio
async def test_it_returns_the_previous_runs_fields(monkeypatch):
    asked = []

    async def previous_run(tenant_id, workflow_id, execution_id):
        asked.append((tenant_id, workflow_id, execution_id))
        return {"id": "run-before", "completed_at": datetime(2026, 12, 12, 21, 0),
                "output_data": {"health": {"healthy": False}}}

    monkeypatch.setattr(prn, "previous_run", previous_run)
    out = await _node(fields={"was_healthy": "health.healthy"}).execute({"health": {"healthy": True}}, CONTEXT)
    assert asked == [("t1", "wf-1", "run-now")]
    assert out["previous"] == {"found": True, "execution_id": "run-before",
                               "completed_at": "2026-12-12T21:00:00", "was_healthy": False}


@pytest.mark.asyncio
async def test_a_first_run_finds_nothing(monkeypatch):
    async def previous_run(tenant_id, workflow_id, execution_id):
        return None

    monkeypatch.setattr(prn, "previous_run", previous_run)
    out = await _node(fields={"was_healthy": "health.healthy"}, output_key="was").execute({}, CONTEXT)
    assert out["was"] == {"found": False, "execution_id": None, "completed_at": None, "was_healthy": None}


@pytest.mark.asyncio
async def test_it_needs_fields_and_the_runs_tenant_and_workflow(monkeypatch):
    async def previous_run(*args):  # pragma: no cover - must not be reached
        raise AssertionError("no lookup without a tenant and a workflow")

    monkeypatch.setattr(prn, "previous_run", previous_run)
    with pytest.raises(ValueError, match="fields"):
        await _node().execute({}, CONTEXT)
    with pytest.raises(ValueError, match="fields"):
        await _node(fields={"x": ""}).execute({}, CONTEXT)
    with pytest.raises(ValueError, match="tenant"):
        await _node(fields={"x": "a"}).execute({}, {"workflow_definition_id": "wf-1"})
    with pytest.raises(ValueError, match="workflow"):
        await _node(fields={"x": "a"}).execute({}, {"tenant_id": "t1"})


def test_it_is_registered_as_previous_run():
    from nodes.registry import node_registry

    config = NodeConfig(name="was", type=NodeType.TASK, parameters={"custom_node_type": "previousRun"})
    assert node_registry.resolve_node_class(config) is PreviousRunNode
