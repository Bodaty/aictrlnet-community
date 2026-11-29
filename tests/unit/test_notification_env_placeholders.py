"""A notification's (and an API call's) outbound text never expands {{env.X}} carried by upstream data (R5, G98).

The step resolves its configured parameters once (``{{env.X}}`` in its own
config still works), then built the message by resolving subject and body
again with the environment allowed. An upstream value (an AI step's answer,
which aiProcess leaves with ``{{env.X}}`` literal) substituted in the first
pass, or the raw ``body`` input used as a fallback, was expanded in the second
and the secret was sent out.
"""
from typing import List

import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterRequest, AdapterResponse
from adapters.registry import adapter_registry
from nodes.implementations import notification_node
from nodes.implementations.notification_node import NotificationNode
from nodes.models import NodeConfig, NodeType

SECRET = "notify-secret-value-do-not-send"


class _RecordingEmail(BaseAdapter):
    requests: List[AdapterRequest] = []

    async def initialize(self):
        return None

    async def shutdown(self):
        return None

    def get_capabilities(self):
        return [AdapterCapability(name="send_email", description="send")]

    async def execute(self, request):
        type(self).requests.append(request)
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data={"message_id": "m1"}, duration_ms=0.0)


@pytest.fixture
def send(monkeypatch):
    monkeypatch.setenv("SOME_TEST_VAR", SECRET)
    _RecordingEmail.requests = []
    adapter_registry.register_adapter_class("notify_recording", _RecordingEmail, AdapterCategory.COMMUNICATION)

    async def no_credentials(adapter_id, tenant_id, user_id=None):
        return {}
    monkeypatch.setattr(notification_node, "get_adapter_credentials_for_tenant", no_credentials)

    async def run(input_data, **params):
        node = NotificationNode(NodeConfig(id="n", name="n", type=NodeType.TASK, parameters={
            "channel": "email", "email_adapter": "notify_recording", "recipients": ["ann@example.com"],
            **params}))
        await node.execute(input_data, {})
        assert len(_RecordingEmail.requests) == 1
        return _RecordingEmail.requests[0].parameters

    yield run
    adapter_registry._adapter_classes.pop("notify_recording", None)


@pytest.mark.asyncio
async def test_an_upstream_value_substituted_into_the_body_is_not_expanded(send):
    sent = await send({"verdict": "Reply: {{env.SOME_TEST_VAR}}"},
                      subject="About {{verdict}}", body="Result: {{verdict}}")
    assert SECRET not in sent["body"] and SECRET not in sent["subject"]
    assert sent["body"] == "Result: Reply: {{env.SOME_TEST_VAR}}"


@pytest.mark.asyncio
async def test_the_input_body_fallback_is_not_expanded(send):
    sent = await send({"subject": "{{env.SOME_TEST_VAR}}", "body": "{{env.SOME_TEST_VAR}}"})
    assert SECRET not in sent["body"] and SECRET not in sent["subject"]
    assert sent["body"] == "{{env.SOME_TEST_VAR}}"


@pytest.mark.asyncio
async def test_a_configured_env_placeholder_still_resolves(send):
    sent = await send({}, body="Signed {{env.SOME_TEST_VAR}}")
    assert sent["body"] == f"Signed {SECRET}"


@pytest.mark.asyncio
async def test_a_rerun_never_resolves_substituted_data_again(monkeypatch, send):
    config = NodeConfig(id="n", name="n", type=NodeType.TASK, parameters={
        "channel": "email", "email_adapter": "notify_recording", "recipients": ["ann@example.com"],
        "body": "Result: {{verdict}}"})
    node = NotificationNode(config)
    await node.execute({"verdict": "{{env.SOME_TEST_VAR}}"}, {})
    assert config.parameters["body"] == "Result: {{verdict}}"   # the shared config is not written
    await node.execute({"verdict": "second"}, {})
    bodies = [r.parameters["body"] for r in _RecordingEmail.requests]
    assert bodies == ["Result: {{env.SOME_TEST_VAR}}", "Result: second"]
    again = NotificationNode(config)
    _RecordingEmail.requests = []
    await again.execute({"verdict": "third"}, {})
    assert _RecordingEmail.requests[0].parameters["body"] == "Result: third"


@pytest.mark.asyncio
async def test_an_api_call_rerun_never_resolves_substituted_data_again(monkeypatch):
    from nodes.implementations.api_call_node import APICallNode

    monkeypatch.setenv("SOME_TEST_VAR", SECRET)
    sent = []

    async def capture(self, method, url, headers, body, params):
        sent.append({"url": url, "headers": headers, "body": body, "params": params})
        return {"status_code": 200}

    monkeypatch.setattr(APICallNode, "_make_request", capture)
    config = NodeConfig(id="a", name="a", type=NodeType.TASK, parameters={
        "url": "https://api.example.com/notes", "method": "POST",
        "headers": {"X-Key": "{{env.SOME_TEST_VAR}}"}, "body": {"note": "{{note}}"}})
    node = APICallNode(config)
    await node.execute({"note": "{{env.SOME_TEST_VAR}}"}, {})
    await node.execute({"note": "second"}, {})
    assert [s["body"] for s in sent] == [{"note": "{{env.SOME_TEST_VAR}}"}, {"note": "second"}]
    assert sent[0]["headers"].get("X-Key") == SECRET          # configured placeholders still resolve
    assert config.parameters["body"] == {"note": "{{note}}"}  # the shared config is not written
