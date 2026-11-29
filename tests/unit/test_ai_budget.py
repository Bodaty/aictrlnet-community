"""Per-tenant daily AI budget (G96): checked before every aiProcess call, fails closed.

A tenant's ``settings["daily_ai_budget_usd"]`` caps what its AI steps may spend in
one UTC day. Spend counts in Postgres (``daily_counters``), never Redis, so the
cap holds on hosted, which runs no Redis. Tests marked by the ``test_engine``
fixture use the real database and skip where there is none.
"""
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import List

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterRequest, AdapterResponse
from adapters.registry import adapter_registry
from core import ai_budget, daily_counters
from core.ai_budget import AIBudgetExceeded, check_budget, record_spend
from core.daily_counters import CounterUnavailable
from nodes.implementations.ai_process_node import AIProcessNode
from nodes.models import NodeConfig, NodeType


@pytest.fixture(autouse=True)
def fresh_budget_state():
    ai_budget._reset_for_tests()
    yield
    ai_budget._reset_for_tests()


# ---------------------------------------------------------------- real database

@pytest.fixture
def app_session_maker(test_engine, monkeypatch):
    import core.database as database
    from core.config import get_settings

    engine = create_async_engine(str(get_settings().DATABASE_URL), poolclass=NullPool,
                                 connect_args={"server_settings": database._SESSION_DEFAULTS})
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(database, "get_session_maker", lambda: maker)
    return maker


async def _make_tenant(maker, settings):
    from models.tenant import Tenant

    tenant_id = f"test-budget-{uuid.uuid4().hex[:8]}"
    async with maker() as db:
        db.info["is_admin"] = True
        db.add(Tenant(id=tenant_id, name=tenant_id, display_name=tenant_id, settings=settings))
        await db.commit()
    return tenant_id


@pytest_asyncio.fixture
async def make_tenant(app_session_maker):
    made = []

    async def make(settings):
        tenant_id = await _make_tenant(app_session_maker, settings)
        made.append(tenant_id)
        return tenant_id

    yield make
    async with app_session_maker() as db:
        db.info["is_admin"] = True
        for tenant_id in made:
            await db.execute(text("DELETE FROM daily_counters WHERE tenant_id = :t"), {"t": tenant_id})
            await db.execute(text("DELETE FROM tenants WHERE id = :t"), {"t": tenant_id})
        await db.commit()


@pytest.mark.asyncio
async def test_no_budget_set_never_blocks(make_tenant):
    tenant = await make_tenant({})
    await check_budget(tenant)
    assert await ai_budget.daily_budget_usd(tenant) is None
    assert await daily_counters.read(tenant, ai_budget.SPEND_KEY) == Decimal(0)


@pytest.mark.asyncio
async def test_spend_over_budget_blocks_next_call(make_tenant):
    tenant = await make_tenant({"daily_ai_budget_usd": 3.00})
    await check_budget(tenant)
    await record_spend(tenant, 3.0000001)
    with pytest.raises(AIBudgetExceeded):
        await check_budget(tenant)


@pytest.mark.asyncio
async def test_spend_under_budget_does_not_block(make_tenant):
    tenant = await make_tenant({"daily_ai_budget_usd": 3.00})
    await record_spend(tenant, 2.99)
    await check_budget(tenant)


@pytest.mark.asyncio
async def test_budget_resets_next_utc_day(make_tenant):
    tenant = await make_tenant({"daily_ai_budget_usd": 3.00})
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    await daily_counters.bump(tenant, ai_budget.SPEND_KEY, Decimal("5"), day=yesterday)
    await check_budget(tenant)


@pytest.mark.asyncio
async def test_cap_blocks_with_redis_unconnected(make_tenant, monkeypatch):
    """Every cache lookup gets a cache that never connected, as on hosted."""
    import importlib

    from core.cache import RedisCache

    async def unconnected():
        return RedisCache()

    for name in ("core.cache", "core.rate_limit"):
        monkeypatch.setattr(importlib.import_module(name), "get_cache", unconnected, raising=False)

    tenant = await make_tenant({"daily_ai_budget_usd": 3.00})
    await record_spend(tenant, 3.5)
    with pytest.raises(AIBudgetExceeded):
        await check_budget(tenant)


# ---------------------------------------------------------------- no database needed

def _broken_session_maker(monkeypatch):
    import core.database as database

    def broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(database, "get_session_maker", lambda: broken)


@pytest.mark.asyncio
async def test_counter_unavailable_fails_closed(monkeypatch):
    async def budget(tenant_id):
        return 3.0

    monkeypatch.setattr(ai_budget, "daily_budget_usd", budget)
    _broken_session_maker(monkeypatch)
    with pytest.raises(AIBudgetExceeded):
        await check_budget("t-down")


@pytest.mark.asyncio
async def test_budget_lookup_unavailable_fails_closed(monkeypatch):
    _broken_session_maker(monkeypatch)
    with pytest.raises(AIBudgetExceeded):
        await check_budget("t-down")


@pytest.mark.asyncio
async def test_failed_spend_record_blocks_the_rest_of_the_day(monkeypatch):
    async def budget(tenant_id):
        return 3.0

    async def nothing_spent(tenant_id, key, day=None):
        return Decimal(0)

    async def bump_fails(*args, **kwargs):
        raise CounterUnavailable("database down")

    monkeypatch.setattr(ai_budget, "daily_budget_usd", budget)
    monkeypatch.setattr(daily_counters, "read", nothing_spent)
    await check_budget("t-rec")
    monkeypatch.setattr(daily_counters, "bump", bump_fails)
    await record_spend("t-rec", 0.01)
    with pytest.raises(AIBudgetExceeded):
        await check_budget("t-rec")
    await check_budget("t-other")


@pytest.mark.asyncio
async def test_no_budget_never_touches_the_counter(monkeypatch):
    async def no_budget(tenant_id):
        return None

    async def must_not_read(*args, **kwargs):
        raise AssertionError("the counter was read for a tenant with no budget")

    monkeypatch.setattr(ai_budget, "daily_budget_usd", no_budget)
    monkeypatch.setattr(daily_counters, "read", must_not_read)
    await check_budget("t-free")


@pytest.mark.parametrize("raw, expected", [
    (3, 3.0), ("2.5", 2.5), (None, None), ("", None),
    ("lots", 0.0), (-1, 0.0), (True, 0.0), (float("nan"), 0.0),
])
def test_budget_setting_parsing_fails_closed_on_bad_values(raw, expected):
    assert ai_budget._parse_budget(raw) == expected


def _response(**kw):
    return AdapterResponse(request_id="r", capability="generate", status="success", duration_ms=0.0, **kw)


def _request(**params):
    return AdapterRequest(capability="generate", parameters=params)


def test_cost_uses_the_adapters_own_estimate():
    resp = _response(data={"usage": {"prompt_tokens": 10, "completion_tokens": 10}}, cost=0.0123)
    assert ai_budget.call_cost_usd("claude", _request(prompt="x"), resp) == pytest.approx(0.0123)


def test_cost_from_tokens_uses_the_claude_price_for_a_claude_model():
    from adapters.implementations.ai.claude_adapter import _price_for

    resp = _response(data={"model": "claude-haiku-5-5",
                           "usage": {"input_tokens": 1_000_000, "output_tokens": 1_000_000}}, cost=0.0)
    in_price, out_price = _price_for("claude-haiku-5-5")
    assert ai_budget.call_cost_usd("claude", _request(), resp) == pytest.approx(in_price + out_price)


def test_cost_from_tokens_of_an_unpriced_model_uses_the_highest_price():
    resp = _response(data={"model": "gpt-x", "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}})
    assert ai_budget.call_cost_usd("openai", _request(), resp) == pytest.approx(ai_budget._MAX_PRICE[0])


def test_cost_without_tokens_is_estimated_from_text_at_the_highest_price():
    resp = _response(data={"text": "y" * 300})
    cost = ai_budget.call_cost_usd("openai", _request(prompt="x" * 3000), resp)
    assert cost >= (1000 * ai_budget._MAX_PRICE[0] + 100 * ai_budget._MAX_PRICE[1]) / 1_000_000


def test_the_fallback_price_is_the_highest_claude_price():
    from adapters.implementations.ai.claude_adapter import MODEL_PRICES

    assert ai_budget._MAX_PRICE == (max(p[0] for p in MODEL_PRICES.values()),
                                    max(p[1] for p in MODEL_PRICES.values()))


def test_an_unsplit_token_total_is_priced_at_the_output_rate():
    resp = _response(data={"model": "gpt-x"}, tokens_used=1_000_000)
    assert ai_budget.call_cost_usd("openai", _request(), resp) == pytest.approx(ai_budget._MAX_PRICE[1])


def test_a_local_model_costs_nothing():
    resp = _response(data={"usage": {"prompt_tokens": 1000, "completion_tokens": 1000}})
    assert ai_budget.call_cost_usd("ollama", _request(), resp) == 0.0


# ---------------------------------------------------------------- the aiProcess step

class _CountingAdapter(BaseAdapter):
    calls: List[AdapterRequest] = []

    async def initialize(self):
        return None

    async def shutdown(self):
        return None

    def get_capabilities(self):
        return [AdapterCapability(name="generate", description="generate")]

    async def execute(self, request):
        type(self).calls.append(request)
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data={"text": "ok", "model": "claude-haiku-5-5",
                                     "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
                                               "total_tokens": 1100}},
                               duration_ms=0.0, cost=0.002)


@pytest.fixture
def budget_node(monkeypatch, loop_local_app_sessions):
    monkeypatch.delenv("LLM_SCRIPTED_MODE", raising=False)
    _CountingAdapter.calls = []
    adapter_registry.register_adapter_class("budget_counting", _CountingAdapter, AdapterCategory.AI)

    async def no_org_adapter(self, tenant_id):
        return None

    async def honour_adapter(self, adapter_id, tenant_id):
        return adapter_id

    monkeypatch.setattr(AIProcessNode, "_resolve_org_adapter", no_org_adapter)
    monkeypatch.setattr(AIProcessNode, "_enforce_trial_restriction", honour_adapter)
    yield AIProcessNode(NodeConfig(id="vote", name="vote", type=NodeType.TASK, parameters={
        "ai_task": "generate", "adapter_id": "budget_counting", "model": "claude-haiku-5-5", "prompt": "hi"}))
    adapter_registry._adapter_classes.pop("budget_counting", None)


@pytest.mark.asyncio
async def test_ai_process_node_raises_budget_exceeded_before_calling_adapter(budget_node, monkeypatch):
    async def budget(tenant_id):
        return 3.0

    async def spent(tenant_id, key, day=None):
        return Decimal("3.5")

    monkeypatch.setattr(ai_budget, "daily_budget_usd", budget)
    monkeypatch.setattr(daily_counters, "read", spent)
    with pytest.raises(AIBudgetExceeded):
        await budget_node.execute({}, {"tenant_id": "t-over"})
    assert _CountingAdapter.calls == []


@pytest.mark.asyncio
async def test_ai_process_node_records_the_calls_cost(budget_node, monkeypatch):
    bumps = []

    async def budget(tenant_id):
        return 3.0

    async def nothing_spent(tenant_id, key, day=None):
        return Decimal(0)

    async def bump(tenant_id, key, amount, day=None):
        bumps.append((tenant_id, key, amount))
        return amount

    monkeypatch.setattr(ai_budget, "daily_budget_usd", budget)
    monkeypatch.setattr(daily_counters, "read", nothing_spent)
    monkeypatch.setattr(daily_counters, "bump", bump)
    out = await budget_node.execute({}, {"tenant_id": "t-under"})
    assert out["generated_text"] == "ok"
    assert len(_CountingAdapter.calls) == 1
    assert bumps == [("t-under", ai_budget.SPEND_KEY, Decimal("0.002"))]


@pytest.mark.asyncio
async def test_ai_process_node_without_a_budget_records_nothing(budget_node, monkeypatch):
    async def no_budget(tenant_id):
        return None

    async def must_not_bump(*args, **kwargs):
        raise AssertionError("spend was counted for a tenant with no budget")

    monkeypatch.setattr(ai_budget, "daily_budget_usd", no_budget)
    monkeypatch.setattr(daily_counters, "bump", must_not_bump)
    await budget_node.execute({}, {"tenant_id": "t-free"})
    assert len(_CountingAdapter.calls) == 1


@pytest.mark.asyncio
async def test_failed_record_after_unreadable_budget_never_blocks_an_unbudgeted_tenant(budget_node, monkeypatch):
    """Budget unreadable at record time, then the record fails: a tenant never seen
    with a budget must not be paused for the day."""
    reads = iter([None, CounterUnavailable("database blip")])

    async def flaky_budget(tenant_id):
        r = next(reads, None)
        if isinstance(r, Exception):
            raise r
        return r

    async def bump_fails(*args, **kwargs):
        raise CounterUnavailable("database down")

    monkeypatch.setattr(ai_budget, "daily_budget_usd", flaky_budget)
    monkeypatch.setattr(daily_counters, "bump", bump_fails)
    await budget_node.execute({}, {"tenant_id": "t-free"})
    assert "t-free" not in ai_budget._blocked_on
    await check_budget("t-free")


@pytest.mark.asyncio
async def test_record_spend_failure_without_a_known_budget_does_not_block(monkeypatch):
    async def bump_fails(*args, **kwargs):
        raise CounterUnavailable("database down")

    async def no_budget(tenant_id):
        return None

    monkeypatch.setattr(daily_counters, "bump", bump_fails)
    monkeypatch.setattr(ai_budget, "daily_budget_usd", no_budget)
    assert await record_spend("t-unknown", 0.01) == Decimal("0.01")
    assert "t-unknown" not in ai_budget._blocked_on
    await check_budget("t-unknown")


@pytest.mark.asyncio
async def test_a_stale_block_clears_when_the_tenant_no_longer_has_a_budget(monkeypatch):
    budget = {"value": 3.0}

    async def current_budget(tenant_id):
        return budget["value"]

    async def nothing_spent(tenant_id, key, day=None):
        return Decimal(0)

    async def bump_fails(*args, **kwargs):
        raise CounterUnavailable("database down")

    monkeypatch.setattr(ai_budget, "daily_budget_usd", current_budget)
    monkeypatch.setattr(daily_counters, "read", nothing_spent)
    monkeypatch.setattr(daily_counters, "bump", bump_fails)
    await check_budget("t-was-budgeted")
    await record_spend("t-was-budgeted", 0.01)
    with pytest.raises(AIBudgetExceeded):
        await check_budget("t-was-budgeted")
    budget["value"] = None
    await check_budget("t-was-budgeted")
    assert "t-was-budgeted" not in ai_budget._blocked_on
    budget["value"] = 3.0
    await check_budget("t-was-budgeted")
