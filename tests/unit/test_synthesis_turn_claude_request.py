"""The conversation's synthesis turn is a request Claude accepts.

After running tools, the Community conversation asks the model to put the results into words. It
sent an assistant turn whose tool calls had no ids, then tool results with no ids, with no tools
defined. Through the Claude adapter that became tool_use / tool_result blocks with empty ids and no
tool definitions, which the Messages API rejects, so every Claude-backed turn that ran a tool fell
back to the model-free summary. The synthesis now gives the model the results as text in a user
turn, which every provider accepts.
"""
import json

import httpx
import pytest

from adapters.implementations.ai.claude_adapter import ClaudeAdapter
from adapters.models import AdapterCategory, AdapterConfig
from adapters.tool_calling import ToolCallingRequest


def messages_api_problems(payload):
    """What the Messages API would reject in ``payload`` (the subset synthesis can hit)."""
    problems, tool_use_ids = [], set()
    has_tool_blocks = False
    for message in payload["messages"]:
        for block in message["content"] if isinstance(message["content"], list) else []:
            if block.get("type") == "tool_use":
                has_tool_blocks = True
                if not block.get("id"):
                    problems.append("tool_use without an id")
                tool_use_ids.add(block.get("id"))
            if block.get("type") == "tool_result":
                has_tool_blocks = True
                if block.get("tool_use_id") not in tool_use_ids or not block.get("tool_use_id"):
                    problems.append("tool_result answering no tool_use")
    if has_tool_blocks and not payload.get("tools"):
        problems.append("tool blocks without tool definitions")
    if payload["messages"][-1]["role"] != "user":
        problems.append("does not end with a user message")
    return problems


class _Call:
    def __init__(self, name, arguments, id=None):
        self.name, self.arguments, self.id = name, arguments, id


async def _claude_payload(messages, monkeypatch):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "m", "model": "claude-opus-5-5", "stop_reason": "end_turn",
                                         "content": [{"type": "text", "text": "Done."}],
                                         "usage": {"input_tokens": 1, "output_tokens": 1}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *a, **k: real_client(*a, **{**k, "transport": httpx.MockTransport(handler)}))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    adapter = ClaudeAdapter(AdapterConfig(name="claude", category=AdapterCategory.AI, api_key="k"))
    await adapter.chat_with_tools(ToolCallingRequest(model="claude-opus-5-5", messages=messages, tools=[]))
    return sent[-1]


@pytest.mark.parametrize("call_id", ["toolu_01", None])  # a native call, and one parsed from text
@pytest.mark.asyncio
async def test_the_synthesis_request_after_a_tool_is_one_claude_accepts(call_id, monkeypatch):
    from services.enhanced_conversation_manager import synthesis_messages

    history = [{"role": "system", "content": "You are helpful."},
               {"role": "user", "content": "Create a workflow called Intake"}]
    calls = [_Call("create_workflow", {"name": "Intake"}, call_id)]
    results = [type("R", (), {"success": True, "data": {"id": "wf-1", "name": "Intake"}, "error": None})()]
    payload = await _claude_payload(synthesis_messages(history, calls, results), monkeypatch)
    assert messages_api_problems(payload) == []
    assert "wf-1" in json.dumps(payload["messages"][-1])  # the model still sees the result


@pytest.mark.asyncio
async def test_the_old_synthesis_shape_was_a_request_claude_rejects(monkeypatch):
    """Pins the defect: the shape the conversation used to send."""
    old = [{"role": "user", "content": "Create a workflow called Intake"},
           {"role": "assistant", "content": "", "tool_calls": [{"name": "create_workflow", "arguments": {}}]},
           {"role": "tool", "content": "{\"id\": \"wf-1\"}"}]
    payload = await _claude_payload(old, monkeypatch)
    assert {"tool_use without an id", "tool blocks without tool definitions"} <= set(messages_api_problems(payload))
