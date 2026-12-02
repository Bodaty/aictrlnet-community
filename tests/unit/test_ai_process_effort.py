"""A model step asks for the org's reasoning effort (``OrgLLMSettings.preferred_effort``)
when it names none of its own; with neither, no effort is sent."""

import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterResponse
from adapters.registry import adapter_registry
from llm.org_llm_settings import OrgLLMSettings
from nodes.implementations.ai_process_node import AIProcessNode
from nodes.models import NodeConfig, NodeType


class _Recording(BaseAdapter):
    requests = []

    async def initialize(self):
        return None

    async def shutdown(self):
        return None

    def get_capabilities(self):
        # registers generate, so the step asks for it first and retries as chat when it fails
        return [AdapterCapability(name="generate", description="generate"),
                AdapterCapability(name="chat_completion", description="chat")]

    async def execute(self, request):
        type(self).requests.append((request.capability, dict(request.parameters)))
        if request.capability == "generate":
            return AdapterResponse(request_id=request.id, capability=request.capability, status="error",
                                   error="unsupported", data={}, duration_ms=0.0)
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data={"text": "ok", "model": "m"}, duration_ms=0.0)


@pytest.fixture
def run(monkeypatch, loop_local_app_sessions, ai_step_out_of_trial):
    monkeypatch.delenv("LLM_SCRIPTED_MODE", raising=False)
    adapter_registry.register_adapter_class("effort_recording", _Recording, AdapterCategory.AI)

    async def no_budget(tenant_id):
        return None

    monkeypatch.setattr("core.ai_budget.daily_budget_usd", no_budget)

    async def go(org, **params):
        async def load(self, tenant_id):
            self._org_llm_settings_cache = org
            return org

        monkeypatch.setattr(AIProcessNode, "_load_org_llm_settings", load)
        _Recording.requests = []
        node = AIProcessNode(NodeConfig(id="n", name="n", type=NodeType.TASK, parameters={
            "ai_task": "generate", "adapter_id": "effort_recording", "model": "m", "prompt": "hi", **params}))
        await node.execute({}, {"tenant_id": "t1"})
        return _Recording.requests
    yield go
    # Left registered, it would be what a later test's auto-selected step resolves to.
    adapter_registry._adapter_classes.pop("effort_recording", None)


@pytest.mark.asyncio
async def test_the_orgs_effort_reaches_the_request_and_its_chat_retry(run):
    requests = await run(OrgLLMSettings(preferred_provider="anthropic", preferred_effort="low"))
    assert [(c, p.get("effort")) for c, p in requests] == [("generate", "low"), ("chat_completion", "low")]


@pytest.mark.asyncio
async def test_the_steps_effort_wins(run):
    requests = await run(OrgLLMSettings(preferred_effort="low"), effort="high")
    assert {p.get("effort") for _, p in requests} == {"high"}


@pytest.mark.asyncio
async def test_no_effort_is_sent_when_none_is_set(run):
    for org in (OrgLLMSettings(), None):
        requests = await run(org)
        assert all("effort" not in p for _, p in requests)


def test_effort_values_are_checked():
    with pytest.raises(ValueError):
        OrgLLMSettings(preferred_effort="extreme")
