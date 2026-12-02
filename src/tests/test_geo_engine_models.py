"""The GEO answer engines run the models Bobby chose, cost what their cited prices say, and a
scorecard's cost can be estimated from llm/model_prices before a run.

Claude's GEO engine moves from claude-opus-4-8 to claude-sonnet-5-5 (Bobby, 1 Dec 2026) through the
GEO-only constant, never the adapter-wide default. Its answer's cost is the tokens at the model's
price plus each web search ($10 per 1,000, Anthropic pricing); it used to report 0.0.
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest


def _resp(payload):
    r = MagicMock()
    r.raise_for_status = MagicMock()
    r.json = MagicMock(return_value=payload)
    return r


def _claude(payload):
    from adapters.implementations.ai.claude_adapter import ClaudeAdapter

    adapter = ClaudeAdapter(AdapterConfig(name="claude", category=AdapterCategory.AI, api_key="x"))
    adapter.client = AsyncMock()
    adapter.client.post = AsyncMock(return_value=_resp(payload))
    return adapter


ANSWER = {
    "content": [{"type": "text", "text": "BrandX is great.",
                 "citations": [{"type": "web_search_result_location", "url": "https://a.com", "title": "A"}]}],
    "usage": {"input_tokens": 20_000, "output_tokens": 1_000, "server_tool_use": {"web_search_requests": 2}},
    "model": "claude-sonnet-5-5", "id": "msg_x",
}


@pytest.mark.asyncio
async def test_the_claude_geo_engine_asks_for_sonnet_5_5_with_the_same_search_tool():
    adapter = _claude(ANSWER)
    await adapter._handle_answer(AdapterRequest(capability="answer", parameters={"query": "what is brandx"}))
    sent = adapter.client.post.call_args.kwargs["json"]
    assert sent["model"] == "claude-sonnet-5-5"
    assert sent["tools"] == [{"type": "web_search_20250305", "name": "web_search"}]


def test_the_geo_claude_model_is_its_own_setting():
    """The GEO engine reads its model from GEO_ENGINES, not the adapter-wide default (which
    happens to be the same model since 1 Dec 2026)."""
    from adapters.implementations.ai.claude_adapter import GEO_ANSWER_MODEL
    from llm import model_prices

    assert GEO_ANSWER_MODEL == model_prices.GEO_ENGINES["claude"].model


@pytest.mark.asyncio
async def test_a_claude_answer_costs_its_tokens_and_its_searches():
    response = await _claude(ANSWER)._handle_answer(
        AdapterRequest(capability="answer", parameters={"query": "what is brandx"}))
    assert response.cost == pytest.approx((20_000 * 2.0 + 1_000 * 10.0) / 1_000_000 + 2 * 0.010)
    assert response.data["model"] == "claude-sonnet-5-5" and response.data["search_queries"] == 2


def test_a_geo_call_can_be_priced_before_a_run():
    from llm import model_prices

    claude = model_prices.GEO_ENGINES["claude"]
    assert claude.model == "claude-sonnet-5-5"
    assert model_prices.estimate_geo_call_usd("claude", input_tokens=20_000, output_tokens=1_000, searches=2) \
        == pytest.approx(0.07)
    gemini = model_prices.GEO_ENGINES["gemini"]
    assert gemini.model == "gemini-3.5-flash-lite"
    assert model_prices.estimate_geo_call_usd("gemini", input_tokens=1_000, output_tokens=600, searches=3) \
        == pytest.approx((1_000 * 0.30 + 600 * 2.50) / 1_000_000 + 3 * 0.014)


OPENAI_ANSWER = {
    "id": "resp_x", "model": "gpt-6.1-terra", "status": "completed",
    "output": [
        {"type": "web_search_call", "id": "ws_1", "status": "completed"},
        {"type": "web_search_call", "id": "ws_2", "status": "completed"},
        {"type": "message", "role": "assistant", "content": [{
            "type": "output_text", "text": "BrandX is great.",
            "annotations": [{"type": "url_citation", "url": "https://a.com", "title": "A"}]}]},
    ],
    "usage": {"input_tokens": 15_000, "output_tokens": 1_000, "total_tokens": 16_000},
}


def _openai(payload):
    from adapters.implementations.ai.openai_adapter import OpenAIAdapter

    adapter = OpenAIAdapter(AdapterConfig(name="openai", category=AdapterCategory.AI, api_key="x"))
    adapter.client = AsyncMock()
    adapter.client.post = AsyncMock(return_value=_resp(payload))
    return adapter


@pytest.mark.asyncio
async def test_the_openai_geo_engine_asks_for_gpt_6_1_terra_and_records_the_served_model():
    adapter = _openai(OPENAI_ANSWER)
    response = await adapter._handle_answer(AdapterRequest(capability="answer", parameters={"query": "what is brandx"}))
    sent = adapter.client.post.call_args.kwargs["json"]
    assert sent["model"] == "gpt-6.1-terra" and sent["tools"] == [{"type": "web_search"}]
    assert response.data["model"] == "gpt-6.1-terra"


def test_the_geo_openai_model_is_its_own_setting():
    from adapters.implementations.ai.openai_adapter import OPENAI_GEO_ANSWER_MODEL
    from llm import model_prices

    assert OPENAI_GEO_ANSWER_MODEL == model_prices.GEO_ENGINES["openai"].model


@pytest.mark.asyncio
async def test_an_openai_answer_costs_its_tokens_and_its_searches():
    response = await _openai(OPENAI_ANSWER)._handle_answer(
        AdapterRequest(capability="answer", parameters={"query": "what is brandx"}))
    assert response.cost == pytest.approx((15_000 * 1.0 + 1_000 * 5.0) / 1_000_000 + 2 * 0.010)
    assert response.data["search_queries"] == 2


def test_an_openai_geo_call_can_be_priced_before_a_run():
    from llm import model_prices

    assert model_prices.GEO_ENGINES["openai"].model == "gpt-6.1-terra"
    assert model_prices.estimate_geo_call_usd("openai", input_tokens=15_000, output_tokens=1_000, searches=1) \
        == pytest.approx(0.03)
