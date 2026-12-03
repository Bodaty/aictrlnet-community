"""A conversation's tool history names the adapter and action each execute_integration call ran.

``session.context['v5_tool_history']`` recorded only ``{tool, success, timestamp}``, so every
``execute_integration`` entry read ``tool: "execute_integration"`` with no adapter. Ruling (A) on
adapter credential declarations (3 Dec 2026, platform gap G118) needs a week of history that names
the adapter of each run before a declaration may refuse one. The adapter and action are now recorded
on success, on a refusal from the adapter service and when the call raises.
"""
import pytest

from llm.models import ToolResult
from models.conversation import ConversationSession
from services.enhanced_conversation_manager import EnhancedConversationService
from services.tool_dispatcher import ToolDispatcher


class _AdapterService:
    def __init__(self, outcome):
        self.outcome = outcome

    async def execute_action(self, adapter_name, action, params, user_id):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


async def _history_after(outcome, arguments):
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._services = {"adapter_service": _AdapterService(outcome)}
    result = await dispatcher._execute_integration(arguments, "user-1")
    # What both conversation managers do with every dispatched result.
    if result.data is None:
        result.data = {}
    result.data["tool_name"] = "execute_integration"

    manager = EnhancedConversationService.__new__(EnhancedConversationService)
    session = ConversationSession(context={})
    await manager._update_session_context_v5(session, "send it", "done", [result])
    return result, session.context["v5_tool_history"]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome,success", [
    ({"success": True, "status": "completed"}, True),
    ({"success": False, "error": "Slack refused the message"}, False),
    (RuntimeError("connection reset"), False),
])
async def test_each_execute_integration_run_is_recorded_with_its_adapter(outcome, success):
    result, history = await _history_after(outcome, {"adapter_name": "Slack", "action": "send_message"})
    assert result.success is success
    assert len(history) == 1
    entry = history[0]
    assert entry["tool"] == "execute_integration"
    assert entry["adapter_name"] == "slack"
    assert entry["action"] == "send_message"
    assert entry["success"] is success


@pytest.mark.asyncio
async def test_other_tools_are_recorded_without_an_adapter():
    manager = EnhancedConversationService.__new__(EnhancedConversationService)
    session = ConversationSession(context={})
    result = ToolResult(success=True, data={"tool_name": "list_workflows", "workflows": []})
    await manager._update_session_context_v5(session, "list them", "here", [result])
    entry = session.context["v5_tool_history"][0]
    assert entry["tool"] == "list_workflows"
    assert "adapter_name" not in entry and "action" not in entry
