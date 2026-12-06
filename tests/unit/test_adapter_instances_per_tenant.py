"""An activated adapter configuration is its tenant's alone (6 Dec 2026, security).

``AdapterConfigService.activate_adapter`` decrypts a tenant's credentials into an instance and put it
in the process-wide adapter registry under ``<name>-<version>``. Every tenant then reached it: the
embeddings endpoint served any caller from the first embeddings-capable instance, so one tenant's
request ran on another tenant's key. ``deactivate_adapter`` looked the instance up as
``adapter_registry.adapters`` (no such attribute) under the adapter type (the wrong key), so it never
removed anything and its route always answered 500. And a second tenant activating a configuration
with the same name got "already exists".

An activated instance is now held under its tenant and its configuration id. Readers see the
platform's own instances plus the caller's tenant's, never another tenant's.
"""

import asyncio
import uuid
from types import SimpleNamespace

import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterRequest, AdapterResponse
from adapters.registry import AdapterRegistry

pytestmark = pytest.mark.asyncio

TENANT_A, TENANT_B = "tenant-a", "tenant-b"


class EmbeddingsAdapter(BaseAdapter):
    """Answers embeddings with the key it was built with, so a test sees whose credentials ran."""

    async def initialize(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass

    def get_capabilities(self):
        return [AdapterCapability(name="embeddings", description="embed", required_parameters=["input"])]

    async def execute(self, request: AdapterRequest) -> AdapterResponse:
        return AdapterResponse(
            request_id=request.id, capability=request.capability, status="success",
            data={"embeddings": [{"index": 0, "embedding": [0.0]}],
                  "key": (self.config.credentials or {}).get("api_key")},
            duration_ms=1.0)


@pytest.fixture
def registry(monkeypatch):
    fresh = AdapterRegistry()
    fresh.register_adapter_class("embedder", EmbeddingsAdapter, AdapterCategory.AI)
    import services.adapter_config as service_module
    import adapters.registry as registry_module

    monkeypatch.setattr(service_module, "adapter_registry", fresh)
    monkeypatch.setattr(registry_module, "adapter_registry", fresh)
    monkeypatch.setattr(service_module, "decrypt_data", lambda blob: dict(blob))
    return fresh


class _Session:
    async def commit(self):
        pass


def _config(tenant, key, name="shared-name"):
    return SimpleNamespace(id=uuid.uuid4(), tenant_id=tenant, user_id=f"user-{tenant}", adapter_type="embedder",
                           name=name, credentials={"api_key": key}, settings={}, enabled=False)


def _service():
    from services.adapter_config import AdapterConfigService

    return AdapterConfigService(_Session())


async def test_deactivate_removes_the_instance_activate_created(registry):
    config = _config(TENANT_A, "key-a")
    service = _service()

    assert await service.activate_adapter(config) is True
    assert registry.has_adapter(str(config.id), tenant_id=TENANT_A)

    assert await service.deactivate_adapter(config) is True
    assert not registry.has_adapter(str(config.id), tenant_id=TENANT_A)
    assert config.enabled is False


async def test_configs_with_the_same_name_activate_in_two_tenants(registry):
    a, b = _config(TENANT_A, "key-a"), _config(TENANT_B, "key-b")
    service = _service()

    assert await service.activate_adapter(a) is True
    assert await service.activate_adapter(b) is True  # was "Adapter shared-name-1.0.0 already exists"
    assert registry.has_adapter(str(a.id), tenant_id=TENANT_A)
    assert registry.has_adapter(str(b.id), tenant_id=TENANT_B)


async def test_one_tenant_cannot_remove_another_tenants_instance(registry):
    a = _config(TENANT_A, "key-a")
    await _service().activate_adapter(a)

    assert await registry.remove_adapter(str(a.id), tenant_id=TENANT_B) is False
    assert registry.has_adapter(str(a.id), tenant_id=TENANT_A)
    assert not registry.has_adapter(str(a.id), tenant_id=TENANT_B)


async def test_an_activated_instance_is_not_in_the_shared_pool(registry):
    a = _config(TENANT_A, "key-a")
    await _service().activate_adapter(a)

    assert registry._adapters == {}  # what the agent-tool discovery iterates
    assert await registry.get_adapters_by_capability("embeddings") == []
    assert await registry.get_adapters_by_capability("embeddings", tenant_id=TENANT_B) == []
    assert len(await registry.get_adapters_by_capability("embeddings", tenant_id=TENANT_A)) == 1


async def test_a_platform_key_activated_by_the_platform_serves_every_tenant(registry):
    from core.platform_shared_rows import SYSTEM_TENANT

    platform = _config(SYSTEM_TENANT, "platform-key")
    await _service().activate_adapter(platform)

    found = await registry.get_adapters_by_capability("embeddings", tenant_id=TENANT_B)
    assert [a.config.credentials["api_key"] for a in found] == ["platform-key"]


async def test_embeddings_never_run_on_another_tenants_key(registry):
    from fastapi import HTTPException
    from mcp_server.llm_endpoints import handle_mcp_embeddings
    from schemas.mcp import MCPEmbeddingRequest

    await _service().activate_adapter(_config(TENANT_A, "key-a"))
    request = MCPEmbeddingRequest(input="hello")

    with pytest.raises(HTTPException) as refused:
        await handle_mcp_embeddings(request, current_user=SimpleNamespace(id="user-b", tenant_id=TENANT_B))
    assert refused.value.status_code == 503  # nothing of B's own: no provider, not A's key

    await _service().activate_adapter(_config(TENANT_B, "key-b"))
    answered = await handle_mcp_embeddings(request, current_user=SimpleNamespace(id="user-b", tenant_id=TENANT_B))
    assert answered.data and len(answered.data) == 1


async def test_embeddings_read_the_tenant_from_a_dict_user_too(registry):
    """Business overrides the user dependency with a dict (CLAUDE.md, common mistake 12)."""
    from fastapi import HTTPException
    from mcp_server.llm_endpoints import handle_mcp_embeddings
    from schemas.mcp import MCPEmbeddingRequest

    await _service().activate_adapter(_config(TENANT_A, "key-a"))
    with pytest.raises(HTTPException) as refused:
        await handle_mcp_embeddings(MCPEmbeddingRequest(input="hi"), current_user={"id": "u", "tenant_id": TENANT_B})
    assert refused.value.status_code == 503

