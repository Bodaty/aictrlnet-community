"""vLLM's list_models capability reports an unreachable server as an error, not an empty success.

Found 5 Dec 2026 by the unit DNS guard: with the server unreachable, ``list_models()`` logged the
failure and returned ``[]``, and the capability answered ``status="success"`` with no models, a
result made without I/O (the Tier A sweep's D-1). Ollama's handler already reports the error.
"""

import httpx
import pytest

from adapters.implementations.ai.vllm_adapter import VLLMAdapter
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest


class _Client:
    def __init__(self, outcome):
        self.outcome = outcome

    async def get(self, path):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return httpx.Response(200, json=self.outcome, request=httpx.Request("GET", f"http://vllm:8000/v1{path}"))


def _adapter(outcome):
    adapter = VLLMAdapter(AdapterConfig(name="vllm", category=AdapterCategory.AI, base_url="http://vllm:8000"))
    adapter.client = _Client(outcome)
    return adapter


@pytest.mark.asyncio
async def test_an_unreachable_server_is_an_error():
    r = await _adapter(httpx.ConnectError("refused")).execute(AdapterRequest(capability="list_models", parameters={}))
    assert r.status == "error", r
    assert "models" not in (r.data or {})


@pytest.mark.asyncio
async def test_the_served_models_are_listed():
    r = await _adapter({"data": [{"id": "qwen", "owned_by": "vllm"}, {"id": ""}]}).execute(
        AdapterRequest(capability="list_models", parameters={}))
    assert r.status == "success"
    assert [m["id"] for m in r.data["models"]] == ["qwen"]


@pytest.mark.asyncio
async def test_discovery_still_gets_an_empty_list_when_unreachable():
    assert await _adapter(httpx.ConnectError("refused")).list_models() == []
