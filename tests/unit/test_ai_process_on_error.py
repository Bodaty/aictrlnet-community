"""An AI step may continue past its own failure (``on_error: "continue"``, G102).

With it set, any exception in the step becomes the step's output
``{"error": True, "error_type": <class name>, <output_key>: None}`` and the run
goes on; the spend of a call that was made is still recorded. Without it a
failure fails the step, as before.
"""

import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterResponse
from adapters.registry import adapter_registry
from nodes.implementations.ai_process_node import AIProcessNode
from nodes.models import NodeConfig, NodeType


class _FailingAdapter(BaseAdapter):
    calls = 0

    async def initialize(self):
        return None

    async def shutdown(self):
        return None

    def get_capabilities(self):
        return [AdapterCapability(name="generate", description="generate")]

    async def execute(self, request):
        type(self).calls += 1
        raise TimeoutError("the model did not answer")


class _ErrorStatusAdapter(_FailingAdapter):
    async def execute(self, request):
        type(self).calls += 1
        return AdapterResponse(request_id=request.id, capability=request.capability, status="error",
                               error="overloaded", data={}, duration_ms=0.0)


@pytest.fixture
def node_with(monkeypatch, loop_local_app_sessions):
    monkeypatch.delenv("LLM_SCRIPTED_MODE", raising=False)
    adapter_registry.register_adapter_class("on_error_failing", _FailingAdapter, AdapterCategory.AI)
    adapter_registry.register_adapter_class("on_error_status", _ErrorStatusAdapter, AdapterCategory.AI)
    spent = []

    async def no_budget(tenant_id):
        return None

    async def record_spend(self, tenant_id):
        spent.append(tenant_id)

    monkeypatch.setattr("core.ai_budget.daily_budget_usd", no_budget)
    monkeypatch.setattr(AIProcessNode, "_record_ai_spend", record_spend)

    def make(adapter="on_error_failing", **extra):
        node = AIProcessNode(NodeConfig(id="ocr", name="read", type=NodeType.TASK, parameters={
            "ai_task": "generate", "adapter_id": adapter, "model": "m", "prompt": "read", **extra}))
        node.spent = spent
        return node
    yield make
    # Left registered, these would be what a later test's auto-selected step resolves to.
    adapter_registry._adapter_classes.pop("on_error_failing", None)
    adapter_registry._adapter_classes.pop("on_error_status", None)


@pytest.mark.asyncio
async def test_continue_turns_a_failure_into_an_error_output(node_with):
    node = node_with(on_error="continue", output_key="ocr")
    out = await node.execute({}, {"tenant_id": "t1"})
    assert out == {"error": True, "error_type": "TimeoutError", "ocr": None}
    assert node.spent == ["t1"]                     # the call was made: its spend is still recorded


@pytest.mark.asyncio
async def test_continue_without_output_key(node_with):
    out = await node_with(adapter="on_error_status", on_error="continue").execute({}, {"tenant_id": "t1"})
    assert out == {"error": True, "error_type": "Exception"}


@pytest.mark.asyncio
async def test_continue_covers_failures_before_the_call(node_with, monkeypatch):
    # A tenant out of trial keeps the adapter its step names; a trial tenant's step is moved to the
    # system default, which here is the failing adapter, so the unknown name would never be reached.
    async def out_of_trial(self, adapter_id, tenant_id):
        return adapter_id

    monkeypatch.setattr(AIProcessNode, "_enforce_trial_restriction", out_of_trial)
    out = await node_with(adapter="no_such_adapter", on_error="continue", output_key="ocr").execute({}, {})
    assert out == {"error": True, "error_type": "ValueError", "ocr": None}


@pytest.mark.parametrize("on_error", [None, "fail", "Continue ", True])
@pytest.mark.asyncio
async def test_any_other_value_fails_the_step_as_before(node_with, on_error):
    extra = {} if on_error is None else {"on_error": on_error}
    with pytest.raises(Exception):
        await node_with(output_key="ocr", **extra).execute({}, {"tenant_id": "t1"})


def _raising(exc):
    async def step(self, input_data, context):
        raise exc
    return step


@pytest.mark.parametrize("exc", [
    __import__("core.ai_budget", fromlist=["AIBudgetExceeded"]).AIBudgetExceeded("today's AI budget is spent"),
    __import__("core.phi_egress", fromlist=["PHIEgressRefused"]).PHIEgressRefused("refused"),
    __import__("nodes.content_refs", fromlist=["ContentRefConfigError"]).ContentRefConfigError("no resolver"),
])
@pytest.mark.asyncio
async def test_continue_never_swallows_the_budget_a_phi_refusal_or_a_config_error(node_with, monkeypatch, exc):
    monkeypatch.setattr(AIProcessNode, "_execute_step", _raising(exc))
    with pytest.raises(type(exc)):
        await node_with(on_error="continue", output_key="ocr").execute({}, {"tenant_id": "t1"})


@pytest.mark.asyncio
async def test_continue_covers_a_resolver_refusing_its_content(node_with, monkeypatch):
    from nodes.content_refs import ContentRefError

    monkeypatch.setattr(AIProcessNode, "_execute_step", _raising(ContentRefError("screenshot_unavailable")))
    out = await node_with(on_error="continue", output_key="ocr").execute({}, {"tenant_id": "t1"})
    assert out == {"error": True, "error_type": "ContentRefError", "ocr": None}


@pytest.mark.asyncio
async def test_a_misconfigured_by_reference_step_is_a_config_error(node_with):
    from nodes.content_refs import ContentRefConfigError

    node = node_with(on_error="continue", output_key="ocr", input_ref={"kind": "x", "id": "1"})  # ai_task generate
    with pytest.raises(ContentRefConfigError):
        await node.execute({}, {"tenant_id": "t1"})
    node = node_with(on_error="continue", output_key="ocr", ai_task="custom", capability="analyze_image",
                     input_ref={"kind": "no_such_kind", "id": "1"}, output_sink={"kind": "no_sink", "id": "1"})
    with pytest.raises(ContentRefConfigError):
        await node.execute({}, {"tenant_id": "t1"})


@pytest.mark.asyncio
async def test_the_budget_cap_from_the_real_check_still_fails_the_step(node_with, monkeypatch):
    from core import ai_budget

    async def spent(tenant_id):
        raise ai_budget.AIBudgetExceeded("today's AI budget is spent")

    monkeypatch.setattr(ai_budget, "check_budget", spent)
    with pytest.raises(ai_budget.AIBudgetExceeded):
        await node_with(on_error="continue", output_key="ocr").execute({}, {"tenant_id": "t1"})
