"""Callers moved from execute() to handle_request still see a raised adapter error as they did.

handle_request answers a raised error with an error response unless the request sets raise_errors.
These callers depended on the exception: a notification send aborted and failed its step (on_error);
a channel send's reason named only the error's type, never its text; execute_action reports a raised
call as "failed" with a reference to its logged error, never its text. Each uses a real BaseAdapter whose execute() raises.
"""
import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterConfig

SECRET = "message body for Jane Roe"


class _Raising(BaseAdapter):
    requests = []

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    def get_capabilities(self):
        return [AdapterCapability(name=n, description=n) for n in ("send_message", "webhook", "post")]

    async def execute(self, request):
        type(self).requests.append(request)
        raise ConnectionError(f"upstream reset while sending: {SECRET}")


@pytest.fixture(autouse=True)
def _fresh():
    _Raising.requests = []


async def _ready(name="raising"):
    adapter = _Raising(AdapterConfig(name=name, category=AdapterCategory.COMMUNICATION))
    await adapter.start()
    return adapter


@pytest.mark.asyncio
async def test_a_notification_send_that_raises_fails_the_step(monkeypatch):
    from nodes.implementations.notification_node import NotificationNode
    from nodes.models import NodeConfig, NodeType

    node = NotificationNode(NodeConfig(name="notify", type=NodeType.TASK, parameters={
        "sms_adapter": "raising", "sms_endpoint": "https://sms.example.test/send"}))
    adapter = await _ready()

    async def create(adapter_class, adapter_id, credentials=None):
        return adapter

    monkeypatch.setattr("nodes.implementations.notification_node.adapter_registry.get_adapter_class",
                        lambda name: _Raising)
    monkeypatch.setattr(node, "_create_adapter", create)
    with pytest.raises(ConnectionError):
        await node._send_sms([{"address": "+15550001111"}, {"address": "+15550002222"}],
                             {"subject": "s", "body": "hello"})
    assert len(_Raising.requests) == 1 and _Raising.requests[0].raise_errors is True


@pytest.mark.asyncio
async def test_a_channel_send_that_raises_reports_the_type_not_the_text(monkeypatch):
    from services import channel_outbound

    monkeypatch.setattr(channel_outbound.adapter_registry, "get_adapter_class", lambda name: _Raising)
    monkeypatch.setattr(channel_outbound, "_channel_config", lambda name, given: AdapterConfig(
        name=name, category=AdapterCategory.COMMUNICATION, credentials={"bot_token": "t"}))
    delivery = await channel_outbound.send_text("telegram", "u-1", "hello")
    assert delivery.delivered is False and "ConnectionError" in delivery.reason
    assert SECRET not in delivery.reason


@pytest.mark.asyncio
async def test_execute_action_reports_a_raised_call_as_failed_without_its_text(monkeypatch, caplog):
    import types

    from adapters.registry import adapter_registry
    from services.adapter import AdapterService

    adapter = await _ready("slack")

    async def get_adapter(name):
        return adapter

    class _Db:
        async def execute(self, *args, **kwargs):
            class _Result:
                def scalar_one_or_none(self):
                    return types.SimpleNamespace(id="ad-1")
            return _Result()

    monkeypatch.setattr(adapter_registry, "get_adapter", get_adapter)
    with caplog.at_level("DEBUG"):
        out = await AdapterService(_Db()).execute_action("slack", "send_message", {"text": "hi"}, "u-1")
    assert SECRET not in caplog.text  # not in the log either: a ref and the type only
    # A reference to the logged error, never the error's text (which may carry the message).
    assert out["success"] is False and out["status"] == "failed"
    assert "(ref " in out["error"] and SECRET not in out["error"]
