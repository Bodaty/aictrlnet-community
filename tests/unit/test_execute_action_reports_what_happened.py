"""AdapterService.execute_action reports what happened: completed, failed or not_sent.

With no running instance of the adapter, or when the call raised, it answered success with status
"queued" and "the action will execute when the adapter is started"; nothing was queued or ever ran. The
execute_integration conversation tool and the MCP `adapter` tool passed that on as a success.
"""
import types

import pytest

from adapters.models import AdapterResponse


class _Db:
    def __init__(self, adapter_row):
        self.row = adapter_row

    async def execute(self, *args, **kwargs):
        row = self.row

        class _Result:
            def scalar_one_or_none(self):
                return row
        return _Result()


class _Instance:
    def __init__(self, outcome):
        self.outcome, self.requests = outcome, []

    async def handle_request(self, request):
        self.requests.append(request)
        if self.outcome == "raise":
            raise ConnectionError("upstream reset")
        return AdapterResponse(request_id=request.id, capability=request.capability,
                               status="success" if self.outcome == "ok" else "error",
                               error=None if self.outcome == "ok" else "HTTP 503",
                               data={"sent": True} if self.outcome == "ok" else None, duration_ms=3.0)


async def _run(monkeypatch, instance, row=types.SimpleNamespace(id="ad-1")):
    from adapters.registry import adapter_registry
    from services.adapter import AdapterService

    async def get_adapter(name):
        return instance

    monkeypatch.setattr(adapter_registry, "get_adapter", get_adapter)
    return await AdapterService(_Db(row)).execute_action("slack", "send_message", {"text": "hi"}, "u-1")


@pytest.mark.asyncio
async def test_an_answered_call_is_completed(monkeypatch):
    instance = _Instance("ok")
    out = await _run(monkeypatch, instance)
    assert out["success"] is True and out["status"] == "completed" and out["data"] == {"sent": True}
    assert instance.requests[0].capability == "send_message" and instance.requests[0].user_id == "u-1"


@pytest.mark.asyncio
async def test_a_failed_call_is_failed(monkeypatch):
    out = await _run(monkeypatch, _Instance("error"))
    assert out["success"] is False and out["status"] == "failed" and out["error"] == "HTTP 503"


@pytest.mark.asyncio
async def test_a_call_that_raised_is_failed_not_queued(monkeypatch):
    out = await _run(monkeypatch, _Instance("raise"))
    # The answer carries a reference to the logged error, never the error's own text.
    assert out["success"] is False and out["status"] == "failed" and "(ref " in out["error"]
    assert "upstream reset" not in out["error"]


@pytest.mark.asyncio
async def test_no_running_instance_is_not_sent_not_queued(monkeypatch):
    out = await _run(monkeypatch, None)
    assert out["success"] is False and out["status"] == "not_sent"
    assert "queued" not in str(out).lower()


@pytest.mark.asyncio
async def test_an_unknown_adapter_is_refused(monkeypatch):
    out = await _run(monkeypatch, _Instance("ok"), row=None)
    assert out["success"] is False and "not found" in out["error"]
