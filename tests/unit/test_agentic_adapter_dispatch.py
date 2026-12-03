"""An AI agent framework adapter dispatches its capability.

`AgenticAIAdapter.execute` read `request.metadata`, which `AdapterRequest` doesn't have, so every
call to an agent framework adapter failed with an AttributeError before reaching its capability.
With that fixed, the capabilities that need a kept agent refuse: an adapter keeps no agents between
calls, and they used to answer success with an agent id, state, memory or tools that nothing kept.
"""
import pytest

from adapters.agentic_ai_adapter import AgenticAIAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterConfig, AdapterRequest


KEPT_AGENT_CAPABILITIES = ("create_agent", "get_agent_state", "configure_memory", "add_tools")


class _Agents(AgenticAIAdapter):
    supports_memory = True
    supports_tools = True

    def __init__(self):
        super().__init__(AdapterConfig(name="agents-test", category=AdapterCategory.AI_AGENT, version="1.0.0"))
        self.seen = []

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def create_agent(self, config):
        return {"id": "agent-1", "config": config}

    async def execute_agent(self, agent, request):
        self.seen.append(request)
        return {"output": "Teal."}

    async def get_agent_state(self, agent):
        return {}

    async def _perform_health_check(self):
        return {"status": "healthy"}

    def get_capabilities(self):
        return [AdapterCapability(name=name, description=name, required_parameters=[])
                for name in ("execute_agent", *KEPT_AGENT_CAPABILITIES)]


@pytest.mark.asyncio
async def test_an_execute_agent_request_reaches_the_agent_with_the_runs_tenant():
    adapter = _Agents()
    response = await adapter.execute(AdapterRequest(
        capability="execute_agent", parameters={"agent_id": "agent-1", "input": "Name a colour."},
        context={"tenant_id": "t-a"}))
    assert response.status == "success", response.error
    assert response.data["result"]["output"] == "Teal."
    assert adapter.seen[0]["_tenant_id"] == "t-a"


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", KEPT_AGENT_CAPABILITIES)
async def test_a_capability_that_needs_a_kept_agent_refuses_and_says_how_to_run_one(capability):
    adapter = _Agents()
    response = await adapter.execute(AdapterRequest(
        capability=capability, parameters={"agent_id": "agent-1", "config": {}, "tools": [{"name": "t"}]},
        context={"tenant_id": "t-a"}))
    assert response.status == "error" and response.data is None
    assert "keeps no agents between calls" in response.error and "execute_agent" in response.error
    assert adapter.seen == []
