"""A platform ('system') AI-adapter row is the platform's key: on hosted it runs under the platform's
clamp, or not at all, and every adapter step on the platform's key counts against the tenant's daily
AI budget.

Fix-queue row of 6 Dec 2026 (security/cost, found by our own review; no Trello card). On hosted a
tenant's adapter step resolved its own row, then the 'system' row, then the env key. The adapters
clamp only the env key, so a 'system' Claude row ran any model a step named, for every tenant, with
nothing metered.
"""
import types

import pytest

from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest, AdapterResponse
from core.platform_shared_rows import PLATFORM_KEY
from nodes import template_utils


class _Row:
    def __init__(self, credentials):
        self.credentials = credentials


class _Session:
    """The resolver's two reads: the tenant's own row (none here), then the 'system' row."""

    def __init__(self, system_creds):
        self._rows = [None, _Row(system_creds)]
        self.info = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, _query):
        row = self._rows.pop(0) if self._rows else None
        return types.SimpleNamespace(scalar_one_or_none=lambda: row)


@pytest.fixture(autouse=True)
def edition_adapters(monkeypatch):
    """The edition's adapter classes, as the app registers them. The registry loads them only if it is
    empty at its first read, and an earlier test may have registered a stand-in first."""
    from adapters.registry import adapter_registry

    monkeypatch.setattr(adapter_registry, "_adapter_classes", {})
    monkeypatch.setattr(adapter_registry, "_classes_ensured", False)
    adapter_registry.ensure_adapter_classes()


@pytest.fixture
def system_row(monkeypatch):
    import core.crypto
    import core.database

    def install(creds):
        monkeypatch.setattr(core.database, "get_session_maker", lambda: (lambda: _Session(creds)))
        monkeypatch.setattr(core.database, "bind_session_tenant", lambda session, tenant: None)
        monkeypatch.setattr(core.crypto, "decrypt_data", lambda value: dict(value))
    return install


@pytest.fixture
def hosted(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_TYPE", "cloud")


@pytest.fixture
def self_hosted(monkeypatch):
    monkeypatch.delenv("DEPLOYMENT_TYPE", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)


async def test_hosted_a_system_claude_row_is_marked_as_the_platforms_key(hosted, system_row):
    system_row({"api_key": "sk-platform"})
    got = await template_utils.get_adapter_credentials_for_tenant("claude", "tenant-a", "u1")
    assert got == {"api_key": "sk-platform", PLATFORM_KEY: True}


async def test_hosted_a_system_row_for_an_adapter_without_the_clamp_is_not_used(hosted, system_row):
    system_row({"api_key": "sk-platform"})
    assert await template_utils.get_adapter_credentials_for_tenant("openai", "tenant-a", "u1") is None
    assert await template_utils.resolve_adapter_credentials("deepseek", None, tenant_id="tenant-a",
                                                            user_id="u1") == {}


async def test_hosted_a_system_row_for_a_non_ai_adapter_is_unchanged(hosted, system_row):
    system_row({"api_key": "platform-smtp"})
    assert await template_utils.get_adapter_credentials_for_tenant("email", "tenant-a", "u1") == {
        "api_key": "platform-smtp"}


async def test_self_hosted_a_system_ai_row_is_the_installs_own_key(self_hosted, system_row):
    system_row({"api_key": "sk-install"})
    assert await template_utils.get_adapter_credentials_for_tenant("openai", "tenant-a", "u1") == {
        "api_key": "sk-install"}


def test_every_registered_paid_model_adapter_counts_and_local_ones_do_not():
    for adapter_type in ("claude", "anthropic", "openai", "deepseek", "perplexity", "huggingface"):
        assert template_utils.pays_a_model_provider(adapter_type), adapter_type
    for adapter_type in ("ollama", "vllm", "llamacpp", "email", "slack", "not-an-adapter"):
        assert not template_utils.pays_a_model_provider(adapter_type), adapter_type


def _claude(credentials):
    from adapters.implementations.ai.claude_adapter import ClaudeAdapter
    return ClaudeAdapter(AdapterConfig(name="claude", category=AdapterCategory.AI,
                                       api_key=credentials.get("api_key"), credentials=credentials))


def test_hosted_claude_on_a_system_row_runs_only_what_the_platform_key_may(hosted, monkeypatch):
    from llm.tier_resolver import PlatformModelRefused

    adapter = _claude({"api_key": "sk-platform", PLATFORM_KEY: True})
    monkeypatch.setenv("DEFAULT_LLM_MODEL", "gemini-3.5-flash-vertex")
    with pytest.raises(PlatformModelRefused):
        adapter._platform_model("claude-opus-5-5")
    monkeypatch.setenv("DEFAULT_LLM_MODEL", "claude-sonnet-5-5")
    assert adapter._platform_model("claude-opus-5-5") == "claude-sonnet-5-5"


def test_claude_on_a_tenants_own_key_runs_any_model(hosted, monkeypatch):
    monkeypatch.setenv("DEFAULT_LLM_MODEL", "gemini-3.5-flash-vertex")
    assert _claude({"api_key": "sk-own"})._platform_model("claude-opus-5-5") == "claude-opus-5-5"


class _FakePaidAdapter:
    """Stands in for a paid model adapter (it lives in an implementations.ai package)."""

    __module__ = "adapters.implementations.ai.fake_paid_adapter"
    calls = []

    def __init__(self, config):
        self.config = config

    async def start(self):
        pass

    async def shutdown(self):
        pass

    async def handle_request(self, request: AdapterRequest):
        _FakePaidAdapter.calls.append(request)
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data={"text": "ok"}, cost=0.25, duration_ms=1.0)


@pytest.fixture
def paid_adapter_step(monkeypatch):
    from adapters.registry import adapter_registry
    from core import ai_budget
    from nodes.implementations.adapter_node import AdapterNode
    from nodes.models import NodeConfig, NodeType

    _FakePaidAdapter.calls = []
    budget = {"checked": [], "recorded": []}
    monkeypatch.setattr(adapter_registry, "get_adapter_class",
                        lambda name: _FakePaidAdapter if name == "fake-paid" else None)

    async def check_budget(tenant_id):
        budget["checked"].append(tenant_id)
        if budget.get("spent"):
            raise ai_budget.AIBudgetExceeded("spent")

    async def daily_budget_usd(tenant_id):
        return 1.0

    async def record_spend(tenant_id, usd):
        budget["recorded"].append((tenant_id, usd))

    monkeypatch.setattr(ai_budget, "check_budget", check_budget)
    monkeypatch.setattr(ai_budget, "daily_budget_usd", daily_budget_usd)
    monkeypatch.setattr(ai_budget, "record_spend", record_spend)

    def run(credentials):
        async def resolve(*args, **kwargs):
            return credentials
        monkeypatch.setattr(template_utils, "resolve_adapter_credentials", resolve)
        node = AdapterNode(NodeConfig(name="ask", type=NodeType.ADAPTER,
                                      parameters={"adapter_id": "fake-paid", "capability": "answer"}))
        return node.call_adapter(adapter_id="fake-paid", capability="answer", parameters={"q": "hi"},
                                 context={"tenant_id": "tenant-a", "user_id": "u1"})
    return run, budget


async def test_an_adapter_step_on_the_platforms_key_counts_against_the_budget(paid_adapter_step):
    run, budget = paid_adapter_step
    await run({"api_key": "sk-platform", PLATFORM_KEY: True})
    await run({})  # no saved key: the adapter's environment key, also the platform's
    assert budget["checked"] == ["tenant-a", "tenant-a"]
    assert budget["recorded"] == [("tenant-a", 0.25), ("tenant-a", 0.25)]


async def test_an_adapter_step_on_the_platforms_key_is_refused_once_the_budget_is_spent(paid_adapter_step):
    from core import ai_budget

    run, budget = paid_adapter_step
    budget["spent"] = True
    with pytest.raises(ai_budget.AIBudgetExceeded):
        await run({"api_key": "sk-platform", PLATFORM_KEY: True})
    assert _FakePaidAdapter.calls == []


async def test_an_adapter_step_on_the_tenants_own_key_is_not_budgeted(paid_adapter_step):
    run, budget = paid_adapter_step
    await run({"api_key": "sk-own"})
    assert budget == {"checked": [], "recorded": []}
    assert len(_FakePaidAdapter.calls) == 1
