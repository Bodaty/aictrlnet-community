"""Declarative HTTP adapter: query-key auth and redirect following (G100)."""

import httpx
import pytest

from adapters.implementations.utility import declarative_http_adapter as mod
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest
from core import ssrf


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    monkeypatch.setattr(ssrf, "_resolve", lambda host: {"93.184.216.34"})


def _adapter(handler, *, base_url="https://api.example.com", allowlist=None, auth_type="api_key_header",
             max_redirects=None, method="GET"):
    cap = {"name": "get", "http_method": method, "path": "/start"}
    if max_redirects is not None:
        cap["max_redirects"] = max_redirects
    spec = {"base_url": base_url, "auth_type": auth_type, "auth_config": {"header_name": "X-API-Key"},
            "capabilities": [cap]}
    if allowlist:
        spec["network_allowlist"] = allowlist
    adapter = mod.DeclarativeHTTPAdapter(AdapterConfig(
        name="t", category=AdapterCategory.INTEGRATION, credentials={"api_key": "secret"},
        custom_config={"declarative_spec": spec}))
    adapter.client = httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(handler))
    return adapter


def _redirecting(location, seen):
    def handler(request):
        seen.append(request)
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(200, json={"ok": True})
    return handler


async def _get(adapter):
    return await adapter.execute(AdapterRequest(capability="get", parameters={}))


def test_the_ssrf_guard_is_the_real_one():
    with pytest.raises(ssrf.SSRFError):
        mod.validate_outbound_url("http://169.254.169.254/latest/meta-data")


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["http://169.254.169.254/latest/meta-data", "https://10.0.0.5/x",
                                      "https://127.0.0.1/x"])
async def test_redirect_to_metadata_or_private_address_is_refused(location):
    seen = []
    resp = await _get(_adapter(_redirecting(location, seen), max_redirects=3))
    assert resp.status == "error"
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_redirect_outside_the_allowlist_is_refused():
    seen = []
    resp = await _get(_adapter(_redirecting("https://other.example.net/next", seen),
                               allowlist=["api.example.com"], max_redirects=3))
    assert resp.status == "error" and "allowlist" in resp.error
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_auth_headers_go_to_the_same_origin_only():
    seen = []
    resp = await _get(_adapter(_redirecting("https://api.example.com/next", seen), max_redirects=3))
    assert resp.status == "success" and seen[1].headers.get("X-API-Key") == "secret"

    seen = []
    resp = await _get(_adapter(_redirecting("https://other.example.net/next", seen), max_redirects=3))
    assert resp.status == "success" and seen[0].headers.get("X-API-Key") == "secret"
    assert "X-API-Key" not in seen[1].headers

    seen = []
    resp = await _get(_adapter(_redirecting("https://api.example.com:8443/next", seen), max_redirects=3))
    assert resp.status == "success" and "X-API-Key" not in seen[1].headers


@pytest.mark.asyncio
async def test_https_to_http_redirect_is_refused_even_on_the_same_host():
    seen = []
    resp = await _get(_adapter(_redirecting("http://api.example.com/next", seen), max_redirects=3))
    assert resp.status == "error" and "https" in resp.error
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_without_max_redirects_a_3xx_is_an_error():
    seen = []
    resp = await _get(_adapter(_redirecting("https://api.example.com/next", seen)))
    assert resp.status == "error" and "redirect not followed" in resp.error
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_a_non_get_redirect_is_never_followed():
    seen = []
    resp = await _get(_adapter(_redirecting("https://api.example.com/next", seen), max_redirects=3, method="POST"))
    assert resp.status == "error" and "redirect not followed" in resp.error
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_api_key_query_sends_the_key_in_the_query():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={})

    adapter = _adapter(handler, auth_type="api_key_query")
    adapter._auth_config = {"query_param": "key"}
    resp = await _get(adapter)
    assert resp.status == "success" and seen[0].url.params.get("key") == "secret"
