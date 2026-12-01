"""A timed-out n8n test execution says it timed out.

The handler caught `httpx.TimeoutError`, which httpx doesn't have, so evaluating it raised an
AttributeError about httpx whenever any exception reached it, hiding both the timeout and every
other error. Found while fixing the same bug in langchain-full (G109b) - no Trello card.
"""
import httpx
import pytest

from services.platform_adapters.n8n_adapter import N8nAdapter


def _adapter():
    adapter = N8nAdapter.__new__(N8nAdapter)
    adapter._credentials = {"base_url": "http://n8n.invalid", "auth_method": "api_key", "api_key": "k"}
    return adapter


@pytest.mark.asyncio
async def test_a_timed_out_test_execution_says_it_timed_out(monkeypatch):
    async def post(self, url, **kwargs):
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(Exception, match="timed out after 7 seconds"):
        await _adapter().test_workflow("wf-1", {}, timeout=7)


@pytest.mark.asyncio
async def test_any_other_failure_keeps_its_own_message(monkeypatch):
    async def post(self, url, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(Exception, match="Test execution failed: refused"):
        await _adapter().test_workflow("wf-1", {}, timeout=7)
