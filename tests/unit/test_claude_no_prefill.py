"""No request reaches Claude ending with an assistant turn, and the one caller that could send one says so.

Claude Opus 4.6 and later answer 400 to a request whose last message is the assistant's (a
"prefill"). Every internal caller ends its messages with a user turn or tool results (checked
28 Nov: conversation managers, the AI step, MCP sampling flattens to one prompt). The adapter now
refuses a trailing assistant turn with a clear error before calling the API, without changing
what the caller asked; and MCP /messages, which took the last message as the prompt whatever its
role (turning an assistant prefill into a user question), refuses it with a 400.
"""
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from adapters.implementations.ai.claude_adapter import ClaudeAdapter
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest
from adapters.tool_calling import ToolCallingRequest

PREFILL = [{"role": "user", "content": "Give me JSON"}, {"role": "assistant", "content": "{"}]


@pytest.fixture
def adapter(monkeypatch):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "m", "model": "claude-opus-5-5", "stop_reason": "end_turn",
                                         "content": [{"type": "text", "text": "ok"}],
                                         "usage": {"input_tokens": 1, "output_tokens": 1}})

    a = ClaudeAdapter(AdapterConfig(name="claude", category=AdapterCategory.AI, api_key="k"))
    a.client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://api.anthropic.com/v1")
    real_client = httpx.AsyncClient

    def mocked_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mocked_client)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    a.sent = sent
    return a


@pytest.mark.asyncio
async def test_a_chat_completion_ending_with_an_assistant_turn_is_refused_before_the_api(adapter):
    response = await adapter.execute(AdapterRequest(capability="chat_completion", parameters={
        "model": "claude-opus-5-5", "messages": PREFILL}))
    assert response.status == "error" and "must end with a user message" in response.error
    assert adapter.sent == []


@pytest.mark.asyncio
async def test_a_tool_chat_ending_with_an_assistant_turn_is_refused_before_the_api(adapter):
    with pytest.raises(ValueError, match="must end with a user message"):
        await adapter.chat_with_tools(ToolCallingRequest(model="claude-opus-5-5", messages=PREFILL, tools=[]))
    assert adapter.sent == []


@pytest.mark.asyncio
async def test_a_request_ending_with_a_user_turn_or_tool_results_still_goes_through(adapter):
    response = await adapter.execute(AdapterRequest(capability="chat_completion", parameters={
        "model": "claude-opus-5-5", "messages": [{"role": "user", "content": "hi"}]}))
    assert response.status == "success" and adapter.sent[-1]["messages"][-1]["role"] == "user"


@pytest.mark.asyncio
async def test_mcp_messages_refuses_a_trailing_assistant_turn_with_a_400():
    from mcp_server import llm_endpoints

    request = SimpleNamespace(messages=[SimpleNamespace(role="user", content="Give me JSON"),
                                        SimpleNamespace(role="assistant", content="{")],
                              model=None, temperature=None, max_tokens=None, metadata=None)
    with pytest.raises(HTTPException) as exc:
        await llm_endpoints.handle_mcp_messages(request, current_user=None)
    assert exc.value.status_code == 400 and "end with a user message" in exc.value.detail

    empty = SimpleNamespace(messages=[], model=None, temperature=None, max_tokens=None, metadata=None)
    with pytest.raises(HTTPException) as exc:
        await llm_endpoints.handle_mcp_messages(empty, current_user=None)
    assert exc.value.status_code == 400  # was swallowed into a 500
