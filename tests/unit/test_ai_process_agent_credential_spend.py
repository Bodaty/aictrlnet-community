"""Spend on an agent's own credential is the tenant's own money: recorded, never budgeted.

The daily AI budget (core/ai_budget, G96) caps what the platform pays. A call on the
organisation's own key is recorded and not counted against it (G109); a call on the agent's own
credential (options["ai_credential_id"]) is the same, and its usage row says the agent paid.
"""
from types import SimpleNamespace

import pytest

from core import ai_budget
from nodes.implementations.ai_process_node import AIProcessNode
from nodes.models import NodeConfig, NodeType


class _Adapter:
    async def execute(self, request):
        return SimpleNamespace(metadata={})


@pytest.fixture
def budget(monkeypatch):
    recorded = []

    async def record_spend(tenant_id, usd):
        recorded.append((tenant_id, usd))

    async def daily_budget_usd(tenant_id):
        return 5.0

    monkeypatch.setattr(ai_budget, "call_cost_usd", lambda adapter_id, request, response: 0.25)
    monkeypatch.setattr(ai_budget, "record_spend", record_spend)
    monkeypatch.setattr(ai_budget, "daily_budget_usd", daily_budget_usd)
    return recorded


async def _one_call(paid_by):
    node = AIProcessNode(NodeConfig(id="n", name="ai", type=NodeType.TASK, parameters={}))
    adapter = _Adapter()
    node._meter_adapter_calls(adapter, "openai", tenant_id="t-1", paid_by=paid_by)
    await adapter.execute(SimpleNamespace(context={}))
    return node, await node._record_ai_spend("t-1")


@pytest.mark.asyncio
async def test_spend_on_the_agents_credential_is_recorded_and_not_budgeted(budget):
    node, spend = await _one_call("agent")
    assert spend == 0.25 and budget == [] and node._ai_paid_by == "agent"


@pytest.mark.asyncio
async def test_spend_on_the_organisations_key_is_recorded_and_not_budgeted(budget):
    node, spend = await _one_call("org")
    assert spend == 0.25 and budget == [] and node._ai_paid_by == "org"


@pytest.mark.asyncio
async def test_spend_the_platform_pays_counts_against_the_budget(budget):
    node, spend = await _one_call("platform")
    assert spend == 0.25 and budget == [("t-1", 0.25)] and node._ai_paid_by == "platform"
