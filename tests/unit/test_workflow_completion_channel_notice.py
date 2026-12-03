"""A conversation-triggered workflow's completion notice reaches the originating channel.

events/event_bus.py built the channel adapter as `adapter_class({})`, which every adapter refuses (a
dict has no .name), inside a broad except: no completion notice was ever sent. It now goes through
services.channel_outbound.send_text, the channel webhook's own send path, with the binding's metadata.
"""
import types
from contextlib import asynccontextmanager

import pytest


def _session(bindings, primary):
    return types.SimpleNamespace(channel_bindings=bindings, primary_channel=primary)


@pytest.fixture
def world(monkeypatch):
    import core.database
    from services import channel_outbound

    sent = []
    state = {"session": None}

    class _Result:
        def scalar_one_or_none(self):
            return state["session"]

    class _Db:
        async def execute(self, *args, **kwargs):
            return _Result()

    @asynccontextmanager
    async def factory():
        yield _Db()

    async def send_text(channel_type, recipient_id, text, platform_metadata=None, credentials=None):
        sent.append((channel_type, recipient_id, text, platform_metadata, credentials))
        return channel_outbound.Delivery(True)

    monkeypatch.setattr(core.database, "async_session_factory", factory, raising=False)
    monkeypatch.setattr(channel_outbound, "send_text", send_text)
    return state, sent


def _completed(**extra):
    return {"triggered_by": "conversation", "workflow_id": "wf-1", "duration_ms": 1200,
            "trigger_metadata": {"session_id": "s-1"}, **extra}


@pytest.mark.asyncio
async def test_the_notice_goes_through_the_channel_send_path(world):
    from events.event_bus import notify_channel_on_completion

    state, sent = world
    state["session"] = _session({"telegram": {"sender_id": "u-42", "chat_id": "c-7"}}, "telegram")
    await notify_channel_on_completion("workflow.execution.completed", _completed())
    assert sent == [("telegram", "u-42", "Workflow wf-1 completed in 1200ms.", {"chat_id": "c-7"}, None)]


@pytest.mark.asyncio
async def test_web_sessions_and_other_triggers_send_nothing(world):
    from events.event_bus import notify_channel_on_completion

    state, sent = world
    state["session"] = _session({"web": {"sender_id": "u-1"}}, "web")
    await notify_channel_on_completion("workflow.execution.completed", _completed())
    state["session"] = _session({"telegram": {"sender_id": "u-42"}}, "telegram")
    await notify_channel_on_completion("workflow.execution.completed", _completed(triggered_by="schedule"))
    assert sent == []
