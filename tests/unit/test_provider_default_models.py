"""The adapter-wide Claude and OpenAI defaults are Sonnet 5.5 and gpt-6.1-terra (Bobby, 1 Dec 2026).

A step, agent or organisation that names a model is unchanged; the defaults reach only a call that
names the Claude or OpenAI adapter and no model of its own. Their prices come from llm/model_prices,
and a Claude model the adapter doesn't list is priced at the highest listed Claude price, not as the
(now cheaper) default, so the budget never under-prices an unknown model.
"""
import pytest


def test_the_provider_defaults_are_sonnet_5_5_and_gpt_6_1_terra():
    from llm.tier_resolver import PROVIDER_DEFAULT_MODELS

    assert PROVIDER_DEFAULT_MODELS["anthropic"] == "claude-sonnet-5-5"
    assert PROVIDER_DEFAULT_MODELS["openai"] == "gpt-6.1-terra"


def test_a_step_on_the_claude_adapter_with_no_claude_model_gets_the_new_default():
    from llm.tier_resolver import model_for_adapter

    assert model_for_adapter("claude", "gemini-3.5-flash-lite-vertex") == "claude-sonnet-5-5"
    assert model_for_adapter("openai", "gemini-3.5-flash-lite-vertex") == "gpt-6.1-terra"
    assert model_for_adapter("claude", "claude-opus-5-5") == "claude-opus-5-5"  # a named model stays


def test_an_unlisted_claude_model_is_priced_at_the_highest_listed_price():
    from adapters.implementations.ai.claude_adapter import MODEL_PRICES, _price_for

    highest = max(MODEL_PRICES.values(), key=lambda p: (p[1], p[0]))
    assert _price_for("claude-unlisted-9") == highest == (10.0, 50.0)


def test_the_defaults_are_priced_from_model_prices():
    from llm import model_prices

    assert model_prices.provider_price_per_million("claude-sonnet-5-5") == (2.0, 10.0)
    assert model_prices.provider_price_per_million("gpt-6.1-terra") == (1.0, 5.0)
    assert model_prices.provider_price_per_million("gpt-unlisted") is None


def test_the_budget_prices_an_openai_default_call_from_the_table():
    from types import SimpleNamespace

    from core import ai_budget

    response = SimpleNamespace(cost=0, tokens_used=0, data={
        "model": "gpt-6.1-terra", "usage": {"input_tokens": 10_000, "output_tokens": 2_000}})
    cost = ai_budget.call_cost_usd("openai", SimpleNamespace(parameters={}), response)
    assert cost == pytest.approx((10_000 * 1.0 + 2_000 * 5.0) / 1_000_000)
