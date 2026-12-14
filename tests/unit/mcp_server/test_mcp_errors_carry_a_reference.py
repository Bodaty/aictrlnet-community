"""An MCP client gets a fixed message and a reference when a tool fails, never the error's text.

An unexpected exception can carry SQL, a driver's message, a host name or what the call was given.
The protocol's catch-alls and the tool handlers answer with "Failed to <what> (ref <ref>)"; the log
gets the error's type and the same reference. Messages we write ourselves (ToolExecutionError and
the refusals) still reach the client as written, so it can act on them.
"""
import json

import pytest

from mcp_server import protocol
from mcp_server.protocol import MCPProtocolHandler
from mcp_server.tool_executor import MCPCaller, ToolExecutionError, _handle_list_tenants
from mcp_server.tools import COMMUNITY_TOOLS
from mcp_server.plan_gate import PlanService
from tests.unit.mcp_server.test_tool_executor_pipeline import _StubSession

SECRET = "password=hunter2 SELECT * FROM users WHERE internal-host-7"


class _Plan(PlanService):
    def __init__(self):
        self._cache = {}
        self.db = None

    async def _resolve(self, tenant_id):
        return "enterprise"


def _handler():
    h = MCPProtocolHandler(tools_registry=list(COMMUNITY_TOOLS), db=None, user_id="u1", tenant_id="t1")
    h.plan_service = _Plan()
    return h


def _call(name="list_workflows"):
    return {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": name, "arguments": {}}}


def _no_secret_and_a_ref(response):
    text = json.dumps(response)
    assert "hunter2" not in text and "internal-host-7" not in text and "SELECT" not in text, text
    assert "(ref " in text, text


@pytest.mark.asyncio
async def test_an_unexpected_tool_error_answers_a_reference(monkeypatch):
    async def boom(**_):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(protocol, "execute_tool", boom)
    _no_secret_and_a_ref(await _handler().handle(_call()))


@pytest.mark.asyncio
async def test_a_method_that_fails_answers_a_reference(monkeypatch):
    async def boom(self, message):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(MCPProtocolHandler, "_handle_tools_list", boom)
    _no_secret_and_a_ref(await _handler().handle({"jsonrpc": "2.0", "id": 8, "method": "tools/list"}))


@pytest.mark.asyncio
async def test_our_own_message_still_reaches_the_client(monkeypatch):
    async def refuse(**_):
        raise ToolExecutionError("Workflow not found")

    monkeypatch.setattr(protocol, "execute_tool", refuse)
    assert "Workflow not found" in json.dumps(await _handler().handle(_call()))


@pytest.mark.asyncio
async def test_our_own_errors_from_a_handler_still_reach_the_client(monkeypatch):
    from core.exceptions import InvalidRequest, NotFoundError
    from mcp_server import tool_executor

    for error in (NotFoundError("Agent agent-9 not found"), InvalidRequest("Agent agent-9 not found")):
        async def handler(arguments, db, user_id, error=error):
            raise error

        monkeypatch.setitem(tool_executor.TOOL_HANDLERS, "list_workflows", handler)
        with pytest.raises(ToolExecutionError, match="Agent agent-9 not found"):
            await tool_executor.execute_tool(tool_name="list_workflows", arguments={}, db=_StubSession(), user_id="u1",
                                             tenant_id="t1", plan_service=_Plan())


class _FailingSession:
    async def execute(self, *_a, **_k):
        raise RuntimeError(SECRET)


@pytest.mark.asyncio
async def test_a_tool_handler_answers_a_reference():
    out = await _handle_list_tenants({}, _FailingSession(), "u1",
                                     caller=MCPCaller(user_id="u1", is_superuser=True))
    _no_secret_and_a_ref(out)
