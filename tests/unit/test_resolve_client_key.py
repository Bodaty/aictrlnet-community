"""A client built outside the LLM service picks its key the way the AI step does (G109b).

A key configured for the client wins. Otherwise the tenant's own organisation key pays. Otherwise
the platform pays, and on hosted the platform's key runs only the system default model.
"""
import pytest

from llm import org_keys
from llm.org_keys import resolve_client_key
from llm.tier_resolver import PlatformModelRefused


@pytest.fixture
def org_key(monkeypatch):
    saved = {}
    asked = []

    async def lookup(provider, tenant_id):
        asked.append((provider, tenant_id))
        return saved.get((provider, tenant_id))

    monkeypatch.setattr(org_keys, "org_api_key", lookup)
    return saved, asked


def _deployment(monkeypatch, kind, default):
    monkeypatch.setattr("core.config.get_deployment_type", lambda: kind)
    monkeypatch.setattr("llm.tier_resolver.get_environment_default_model", lambda: default)


@pytest.mark.asyncio
async def test_a_configured_key_wins_and_runs_the_model_asked_for(org_key, monkeypatch):
    saved, asked = org_key
    saved[("openai", "t-a")] = "sk-org-a"
    _deployment(monkeypatch, "cloud", "gpt-4o-mini")
    assert await resolve_client_key("openai", "t-a", "sk-configured", "gpt-5.6") == (
        "sk-configured", "gpt-5.6", "configured")
    assert asked == []


@pytest.mark.asyncio
async def test_the_tenants_own_key_pays_and_runs_the_model_asked_for(org_key, monkeypatch):
    saved, _ = org_key
    saved[("openai", "t-a")] = "sk-org-a"
    _deployment(monkeypatch, "cloud", "gpt-4o-mini")
    assert await resolve_client_key("openai", "t-a", None, "gpt-5.6") == ("sk-org-a", "gpt-5.6", "org")


@pytest.mark.asyncio
async def test_without_a_key_the_platform_pays_and_on_hosted_runs_only_the_default(org_key, monkeypatch):
    _deployment(monkeypatch, "cloud", "gpt-4o-mini")
    assert await resolve_client_key("openai", "t-b", None, "gpt-5.6") == (None, "gpt-4o-mini", "platform")


@pytest.mark.asyncio
async def test_with_no_tenant_the_platform_pays(org_key, monkeypatch):
    _, asked = org_key
    _deployment(monkeypatch, "self-hosted", "gpt-4o-mini")
    assert await resolve_client_key("openai", None, None, "gpt-5.6") == (None, "gpt-5.6", "platform")


@pytest.mark.asyncio
async def test_a_platform_default_from_another_provider_is_refused(org_key, monkeypatch):
    _deployment(monkeypatch, "cloud", "gemini-2.5-flash")
    with pytest.raises(PlatformModelRefused):
        await resolve_client_key("openai", "t-b", None, "gpt-5.6")
