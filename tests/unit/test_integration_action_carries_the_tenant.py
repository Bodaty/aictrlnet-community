"""An integration action from a chat tool carries the caller's tenant to the adapter.

The integration adapters write their what-was-sent audit row under the request's tenant and
write nothing without one. A workflow run passes its tenant in ``request.context``; the
``execute_integration`` tool's path (``AdapterService.execute_action``) passed none.
"""

from types import SimpleNamespace

import pytest


class _Result:
    def scalar_one_or_none(self):
        return SimpleNamespace(id="a-1", name="gmail", enabled=True)


class _Db:
    def __init__(self, tenant_id):
        self.info = {"tenant_id": tenant_id}

    async def execute(self, _query):
        return _Result()


@pytest.mark.asyncio
async def test_an_integration_action_carries_the_callers_tenant(monkeypatch):
    from adapters import registry
    from services.adapter import AdapterService

    seen = {}

    class _Adapter:
        async def handle_request(self, request):
            seen["context"] = request.context
            return SimpleNamespace(status="success", data={}, error=None, duration_ms=1)

    async def get_adapter(_name):
        return _Adapter()

    monkeypatch.setattr(registry.adapter_registry, "get_adapter", get_adapter)
    result = await AdapterService(_Db("tenant-a")).execute_action("gmail", "send_email", {}, "u-1")

    assert result["success"] is True
    assert seen["context"].get("tenant_id") == "tenant-a"
