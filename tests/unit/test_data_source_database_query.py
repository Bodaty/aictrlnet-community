"""A database data source runs its query through the adapter, with the run's credentials and identity.

DataSourceNode built the database adapter as `adapter_class({})`, which every adapter refuses (a dict
has no .name), with no credentials, so a database source never ran. It now uses
BaseNode.call_adapter: a config with the run's resolved credentials, start, handle_request with the
run's identity, shutdown.
"""
import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterResponse


class _Database(BaseAdapter):
    seen = []

    async def initialize(self):
        pass

    async def shutdown(self):
        type(self).seen.append("shutdown")

    def get_capabilities(self):
        return [AdapterCapability(name="query", description="run a query")]

    async def execute(self, request):
        type(self).seen.append((request.capability, dict(request.parameters), dict(request.context),
                                self.config.credentials))
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data={"rows": [{"id": 1}, {"id": 2}]}, duration_ms=1.0)


@pytest.mark.asyncio
async def test_a_database_source_queries_with_the_run_s_credentials_and_identity(monkeypatch):
    import nodes.template_utils as template_utils
    from adapters.registry import adapter_registry
    from nodes.implementations.data_source_node import DataSourceNode
    from nodes.models import NodeConfig, NodeType

    _Database.seen = []
    resolved = []

    async def resolve(adapter_id, adapter_class, tenant_id=None, user_id=None, owner_id=None):
        resolved.append((adapter_id, tenant_id, user_id))
        return {"connection_string": "postgresql://ro@db/practice"}

    monkeypatch.setattr(adapter_registry, "get_adapter_class", lambda name: _Database if name == "postgres" else None)
    monkeypatch.setattr(template_utils, "resolve_adapter_credentials", resolve)
    node = DataSourceNode(NodeConfig(name="rows", type=NodeType.DATABASE, parameters={
        "source_type": "database", "adapter_id": "postgres", "query": "select id from visits",
        "query_params": {"limit": 2}}))
    out = await node.execute({}, {"tenant_id": "t-1", "user_id": "u-1", "execution_id": "e-1"})

    assert out["data"] == [{"id": 1}, {"id": 2}]
    assert resolved == [("postgres", "t-1", "u-1")]
    capability, params, context, credentials = _Database.seen[0]
    assert capability == "query" and params == {"query": "select id from visits", "params": {"limit": 2}}
    assert context["tenant_id"] == "t-1" and context["execution_id"] == "e-1"
    assert credentials == {"connection_string": "postgresql://ro@db/practice"}
    assert _Database.seen[-1] == "shutdown"
