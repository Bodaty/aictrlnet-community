"""On hosted, the Claude and OpenAI adapters run only the system default model on the platform's key.

An adapter built with no key of its own falls back to the platform's environment key (ANTHROPIC_API_KEY,
OPENAI_API_KEY). Clients built outside the LLM service (ai_agent /execute, the agent framework
adapters, the agent factory's bypass paths) build adapters that way, and they ran any model the
platform's key would pay for. Now, on deployment type "cloud", such an adapter is limited to the
system default model (llm.tier_resolver.platform_allowed_model), as the Gemini adapter already was. A
default from another provider is refused with what to do. A configured key, an organisation's or a
user's, runs any model, and self-hosted is unchanged.
"""
import pytest

from adapters.implementations.ai.claude_adapter import ClaudeAdapter
from adapters.implementations.ai.openai_adapter import OpenAIAdapter
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest, AdapterResponse
from llm.tier_resolver import PlatformModelRefused

CASES = [
    (ClaudeAdapter, "ANTHROPIC_API_KEY", "claude-opus-5-5", "claude-haiku-5-5"),
    (OpenAIAdapter, "OPENAI_API_KEY", "gpt-5.6", "gpt-4o-mini"),
]


def _adapter(cls, monkeypatch, sent, key=None):
    async def capture(self, request):
        sent.append(request.parameters["model"])
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data={}, duration_ms=0.0)

    monkeypatch.setattr(cls, "_handle_chat_completion", capture)
    config = dict(name="t", version="1.0.0", category=AdapterCategory.AI)
    if key:
        config.update(api_key=key, credentials={"api_key": key})
    return cls(AdapterConfig(**config))


def _request(model):
    return AdapterRequest(capability="chat_completion",
                          parameters={"model": model, "messages": [{"role": "user", "content": "hi"}]})


def _deployment(monkeypatch, kind, default):
    monkeypatch.setattr("core.config.get_deployment_type", lambda: kind)
    monkeypatch.setattr("llm.tier_resolver.get_environment_default_model", lambda: default)


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,env,asked,default", CASES)
async def test_on_hosted_the_platform_key_runs_only_the_default_model(monkeypatch, cls, env, asked, default):
    monkeypatch.setenv(env, "sk-platform")
    _deployment(monkeypatch, "cloud", default)
    sent = []
    await _adapter(cls, monkeypatch, sent).execute(_request(asked))
    assert sent == [default]


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,env,asked,default", CASES)
async def test_a_configured_key_runs_the_model_asked_for(monkeypatch, cls, env, asked, default):
    monkeypatch.setenv(env, "sk-platform")
    _deployment(monkeypatch, "cloud", default)
    sent = []
    await _adapter(cls, monkeypatch, sent, key="sk-own").execute(_request(asked))
    assert sent == [asked]


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,env,asked,default", CASES)
async def test_a_default_from_another_provider_is_refused_on_the_platform_key(monkeypatch, cls, env, asked, default):
    monkeypatch.setenv(env, "sk-platform")
    _deployment(monkeypatch, "cloud", "gemini-2.5-flash")
    sent = []
    with pytest.raises(PlatformModelRefused, match="Save your organisation's own"):
        await _adapter(cls, monkeypatch, sent).execute(_request(asked))
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("cls,env,asked,default", CASES)
async def test_self_hosted_is_unchanged(monkeypatch, cls, env, asked, default):
    monkeypatch.setenv(env, "sk-platform")
    _deployment(monkeypatch, "self-hosted", default)
    sent = []
    await _adapter(cls, monkeypatch, sent).execute(_request(asked))
    assert sent == [asked]
