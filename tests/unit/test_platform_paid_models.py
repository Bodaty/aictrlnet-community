"""On hosted, the platform's own credentials run only the system default model.

Hosted calls Vertex through its service account (no key), so any Vertex model a caller named
was billed to the platform. A user's own model preference was applied before the trial gate,
the public LLM API and agent configs took an explicit model, an organisation's trial flag was
self-service (the onboarding answer "bring my own key" cleared it with no key), and an AI step
kept whatever adapter it named once that flag was off. So any hosted user could run, say,
gemini-1.5-pro on Vertex at about 35 times the default model's price.

The provider decides, not a list of model names, so a name nobody catalogued
("gemini-2.5-pro-vertex") is held to the default too.
"""
from unittest.mock import AsyncMock

import pytest

from llm.generation import LLMGenerationEngine
from llm.models import LLMRequest, UserLLMSettings

DEFAULT = "gemini-2.5-flash-vertex"


def platform_allowed_model(model):
    from llm.tier_resolver import platform_allowed_model as allowed
    return allowed(model)


@pytest.fixture
def hosted(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_TYPE", "cloud")
    monkeypatch.setenv("DEFAULT_LLM_MODEL", DEFAULT)


@pytest.fixture
def self_hosted(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_TYPE", "self-hosted")
    monkeypatch.setenv("DEFAULT_LLM_MODEL", DEFAULT)


@pytest.mark.parametrize("model", [
    "gemini-2.5-pro-vertex",   # not in any catalogue: the provider decides
    "gemini-1.5-pro-vertex",
    "gemini-2.0-flash-vertex",
    "claude-opus-5-5",
    "gpt-5.6",
])
def test_hosted_holds_a_paid_providers_other_models_to_the_default(hosted, model):
    assert platform_allowed_model(model) == DEFAULT


@pytest.mark.parametrize("model", [
    DEFAULT,
    "gemini-2.5-flash",        # the default as the Vertex adapter names it
    "llama3.1:8b-instruct-q4_K_M",
    "vllm:google/gemma-3-27b-it",
])
def test_hosted_keeps_the_default_and_local_models(hosted, model):
    assert platform_allowed_model(model) == model


def test_self_hosted_is_unchanged(self_hosted):
    assert platform_allowed_model("gemini-2.5-pro-vertex") == "gemini-2.5-pro-vertex"


@pytest.fixture
def engine(monkeypatch):
    e = LLMGenerationEngine()
    monkeypatch.setattr(e, "_get_ollama_models", AsyncMock(return_value=[]))
    return e


@pytest.mark.asyncio
async def test_a_users_own_vertex_preference_runs_the_default_on_hosted(hosted, engine):
    request = LLMRequest(prompt="hi", user_settings=UserLLMSettings(
        user_id="u-1", preferredQualityModel="gemini-2.5-pro-vertex",
        preferredBalancedModel="gemini-2.5-pro-vertex", preferredFastModel="gemini-2.5-pro-vertex"))

    model, _ = await engine._select_model(request)

    assert model == DEFAULT
    assert request.resolution_source == "system_default"


@pytest.mark.asyncio
async def test_an_explicit_vertex_model_runs_the_default_on_hosted(hosted, engine):
    request = LLMRequest(prompt="hi", model_override="gemini-1.5-pro-vertex")

    model, _ = await engine._select_model(request)

    assert model == DEFAULT


@pytest.mark.asyncio
async def test_an_explicit_model_is_kept_on_self_hosted(self_hosted, engine):
    request = LLMRequest(prompt="hi", model_override="gemini-1.5-pro-vertex")

    model, _ = await engine._select_model(request)

    assert model == "gemini-1.5-pro-vertex"


# The AI step -----------------------------------------------------------------------------------

@pytest.fixture
def node(monkeypatch):
    from nodes.implementations.ai_process_node import AIProcessNode
    from nodes.models import NodeConfig, NodeType

    n = AIProcessNode(NodeConfig(id="n", name="ai", type=NodeType.TASK, parameters={}))
    monkeypatch.setattr(n, "_auto_select_adapter", AsyncMock(return_value="llm-service"))
    return n


def _own_key(monkeypatch, has):
    monkeypatch.setattr("nodes.template_utils.tenant_has_own_adapter_credentials",
                        AsyncMock(return_value=has))


@pytest.mark.asyncio
async def test_hosted_ai_step_without_the_tenants_own_key_goes_to_the_system_adapter(hosted, node, monkeypatch):
    _own_key(monkeypatch, False)

    async def not_in_trial(tenant_id, db):  # a self-service flag decides nothing on hosted
        class S:
            trial_mode = False
            def has_own_key(self, provider=None):
                return True
        return S()

    monkeypatch.setattr("llm.org_llm_settings.get_org_llm_settings", not_in_trial)

    assert await node._enforce_trial_restriction("vertex_ai", "tenant-a") == "llm-service"
    assert await node._enforce_trial_restriction("claude", "tenant-a") == "llm-service"


@pytest.mark.asyncio
async def test_hosted_ai_step_keeps_an_adapter_the_tenant_saved_its_own_key_for(hosted, node, monkeypatch):
    _own_key(monkeypatch, True)

    assert await node._enforce_trial_restriction("claude", "tenant-a") == "claude"


@pytest.mark.asyncio
async def test_hosted_ai_step_keeps_a_local_adapter(hosted, node, monkeypatch):
    _own_key(monkeypatch, False)

    assert await node._enforce_trial_restriction("ollama", "tenant-a") == "ollama"


# Onboarding ------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_bring_my_own_key_answer_does_not_end_the_trial(monkeypatch):
    from core.tenant_context import TenantContext
    from llm.org_llm_settings import OrgLLMSettings
    from services.onboarding_service import OnboardingService

    saved = {}

    async def get_settings(tenant_id, db):
        return OrgLLMSettings(trial_mode=True)

    async def save_settings(tenant_id, settings, db):
        saved["settings"] = settings
        return settings

    monkeypatch.setattr("llm.org_llm_settings.get_org_llm_settings", get_settings)
    monkeypatch.setattr("llm.org_llm_settings.save_org_llm_settings", save_settings)
    service = OnboardingService.__new__(OnboardingService)
    service.db = None
    with TenantContext("tenant-a"):  # the signed-in user's tenant
        await service._apply_llm_preference(None, {"value": "bring_own"})

    assert saved["settings"].trial_mode is True
