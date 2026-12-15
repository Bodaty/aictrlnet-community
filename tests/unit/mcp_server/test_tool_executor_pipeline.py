"""Unit tests for the tool_executor pipeline gate order and semantics.

These tests exercise the gating logic without touching real services.
Handlers are replaced with simple awaitables; the DB session is a stub
that emulates the metering SQL.
"""

import pytest

from mcp_server import tool_executor
from mcp_server.metering import QuotaError
from mcp_server.plan_gate import PlanError, PlanService
from mcp_server.tool_executor import execute_tool, ScopeError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _Row:
    def __init__(self, *values):
        self._values = values

    def __iter__(self):
        return iter(self._values)

    def __getitem__(self, i):
        return self._values[i]

    def first(self):
        return self


class _Result:
    def __init__(self, row):
        self._row = row

    def first(self):
        return self._row


class _StubSession:
    def __init__(self, counters=None, over_limit=False):
        self.counters = counters or {}
        self.over_limit = over_limit

    async def execute(self, stmt, params=None):
        sql = str(stmt)
        if "INSERT INTO mcp_meters" in sql:
            if self.over_limit:
                return _Result(None)
            key = (params["tenant_id"], params["meter"])
            self.counters[key] = self.counters.get(key, 0) + int(params["qty"])
            return _Result(_Row(self.counters[key], None))
        if "SELECT counter, period_end" in sql:
            key = (params["tenant_id"], params["meter"])
            return _Result(_Row(self.counters.get(key, 0), None))
        if "UPDATE mcp_meters" in sql:
            return _Result(None)
        if "SELECT response_json" in sql:
            return _Result(None)
        if "INSERT INTO mcp_idempotency_keys" in sql:
            return _Result(None)
        return _Result(None)

    async def commit(self):
        pass

    async def rollback(self):
        pass


class _FakePlanService(PlanService):
    def __init__(self, tier: str):
        # Bypass parent __init__ so we don't need a real db
        self._cache = {}  # type: ignore[assignment]
        self.db = None  # type: ignore[assignment]
        self._tier = tier

    async def _resolve(self, tenant_id):
        return self._tier


class _FakeApiKey:
    def __init__(self, scopes=None):
        self.scopes = scopes or []
        self.id = "ak"
        self.rate_limit_per_tool = None
        self.rate_limit_per_minute = None
        self.rate_limit_per_day = None


@pytest.fixture(autouse=True)
def _reset_rate_bucket(monkeypatch):
    from mcp_server import rate_bucket
    monkeypatch.setattr(rate_bucket, "_redis_client", None, raising=False)
    monkeypatch.setattr(rate_bucket, "_redis_checked", True, raising=False)
    monkeypatch.setattr(rate_bucket, "_memory_state", {}, raising=False)


@pytest.fixture(autouse=True)
def _register_test_tools(monkeypatch):
    """Stub a few handlers for pipeline tests.

    Every override goes through ``monkeypatch.setitem`` so the test
    teardown reverts it. Tools used here (create_workflow,
    list_workflows, evaluate_policy, check_compliance, query_analytics)
    all exist in the real ``TOOL_HANDLERS`` — we're just swapping the
    implementation to a no-side-effects stub for the duration of the
    test so the pipeline-ordering assertions stay deterministic.
    """
    async def _ok(args, db, user_id, **_):
        return {"ok": True, "args": args, "user_id": user_id}

    for name in (
        "list_workflows",
        "create_workflow",
        "evaluate_policy",
        "check_compliance",
        "query_analytics",
    ):
        monkeypatch.setitem(tool_executor.TOOL_HANDLERS, name, _ok)


# ---------------------------------------------------------------------------
# Plan gate ordering
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_plan_gate_denies_community_on_business_tool():
    db = _StubSession()
    svc = _FakePlanService("community")
    with pytest.raises(PlanError):
        await execute_tool(
            tool_name="evaluate_policy",
            arguments={"policy_id": "p1", "content": "x"},
            db=db,
            user_id="u1",
            tenant_id="t1",
            plan_service=svc,
        )


@pytest.mark.asyncio
async def test_plan_gate_allows_business_on_business_tool():
    db = _StubSession()
    svc = _FakePlanService("business")
    out = await execute_tool(
        tool_name="evaluate_policy",
        arguments={"policy_id": "p1", "content": "x"},
        db=db,
        user_id="u1",
        tenant_id="t1",
        plan_service=svc,
    )
    assert out["ok"] is True


@pytest.mark.asyncio
async def test_plan_gate_before_scope_check():
    """If both plan AND scope fail, plan error is raised first."""
    db = _StubSession()
    svc = _FakePlanService("community")
    # API key has no matching scope either — plan should still fire first
    key = _FakeApiKey(scopes=[])
    with pytest.raises(PlanError):
        await execute_tool(
            tool_name="evaluate_policy",
            arguments={"policy_id": "p1", "content": "x"},
            db=db,
            user_id="u1",
            tenant_id="t1",
            api_key=key,
            plan_service=svc,
        )


# ---------------------------------------------------------------------------
# Scope check
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_scope_check_denies_missing_scope():
    db = _StubSession()
    svc = _FakePlanService("business")
    key = _FakeApiKey(scopes=["read:workflows"])  # needs read:policies
    with pytest.raises(ScopeError):
        await execute_tool(
            tool_name="evaluate_policy",
            arguments={"policy_id": "p1", "content": "x"},
            db=db,
            user_id="u1",
            tenant_id="t1",
            api_key=key,
            plan_service=svc,
        )


@pytest.mark.asyncio
async def test_scope_check_rejects_legacy_read_all_phase_b():
    """Phase B (2026-04-23): legacy read:all / write:all scopes are
    no longer accepted at scope-check time. Stored scopes were
    migrated to new taxonomy in Phase A; any key still presenting
    read:all must have been issued out-of-band and must be re-scoped."""
    db = _StubSession()
    svc = _FakePlanService("business")
    key = _FakeApiKey(scopes=["read:all"])
    with pytest.raises(ScopeError):
        await execute_tool(
            tool_name="evaluate_policy",
            arguments={"policy_id": "p1", "content": "x"},
            db=db,
            user_id="u1",
            tenant_id="t1",
            api_key=key,
            plan_service=svc,
        )


@pytest.mark.asyncio
async def test_scope_check_accepts_new_taxonomy():
    db = _StubSession()
    svc = _FakePlanService("business")
    key = _FakeApiKey(scopes=["read:policies"])
    out = await execute_tool(
        tool_name="evaluate_policy",
        arguments={"policy_id": "p1", "content": "x"},
        db=db,
        user_id="u1",
        tenant_id="t1",
        api_key=key,
        plan_service=svc,
    )
    assert out["ok"] is True


@pytest.mark.asyncio
async def test_jwt_user_bypasses_scope_check():
    db = _StubSession()
    svc = _FakePlanService("business")
    # No api_key passed — JWT path, full access
    out = await execute_tool(
        tool_name="evaluate_policy",
        arguments={"policy_id": "p1", "content": "x"},
        db=db,
        user_id="u1",
        tenant_id="t1",
        plan_service=svc,
    )
    assert out["ok"] is True


# ---------------------------------------------------------------------------
# Quota
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_quota_error_on_overage():
    db = _StubSession(over_limit=True)
    svc = _FakePlanService("community")
    with pytest.raises(QuotaError):
        await execute_tool(
            tool_name="create_workflow",
            arguments={"description": "x"},
            db=db,
            user_id="u1",
            tenant_id="t1",
            plan_service=svc,
        )


# ---------------------------------------------------------------------------
# Metrics emitted on all paths
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_metrics_emitted_on_success(monkeypatch):
    calls = []

    def record(tool, status, plan, **_kw):
        calls.append((tool, status, plan))

    from mcp_server import observability
    monkeypatch.setattr(
        observability,
        "record_invocation",
        lambda **kw: record(kw["tool"], kw["status"], kw["plan"]),
    )

    db = _StubSession()
    svc = _FakePlanService("community")
    await execute_tool(
        tool_name="list_workflows",
        arguments={},
        db=db,
        user_id="u1",
        tenant_id="t1",
        plan_service=svc,
    )
    assert calls[-1][0] == "list_workflows"
    assert calls[-1][1] == "success"


@pytest.mark.asyncio
async def test_metrics_emitted_on_plan_denial(monkeypatch):
    calls = []
    from mcp_server import observability
    monkeypatch.setattr(
        observability,
        "record_invocation",
        lambda **kw: calls.append((kw["tool"], kw["status"])),
    )

    db = _StubSession()
    svc = _FakePlanService("community")
    with pytest.raises(PlanError):
        await execute_tool(
            tool_name="check_compliance",
            arguments={"server_id": "s1"},
            db=db,
            user_id="u1",
            tenant_id="t1",
            plan_service=svc,
        )
    assert calls[-1] == ("check_compliance", "plan_denied")


# ---------------------------------------------------------------------------
# OAuth2 tokens and tools with no declared scope (12 Dec 2026)
#
# Before: only an API key was scope-checked. An OAuth2 token (an MCP client that
# registered dynamically and got consent) passed every tool whatever it carried, and a
# tool with no TOOL_SCOPES entry passed for any key.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_an_oauth2_token_missing_the_tools_scope_is_refused():
    with pytest.raises(ScopeError, match="OAuth2 token missing"):
        await execute_tool(
            tool_name="evaluate_policy",
            arguments={"policy_id": "p1", "content": "x"},
            db=_StubSession(), user_id="u1", tenant_id="t1",
            plan_service=_FakePlanService("business"),
            token_scopes=["read:workflows"],
        )


@pytest.mark.asyncio
async def test_an_oauth2_token_with_no_scopes_is_refused():
    with pytest.raises(ScopeError):
        await execute_tool(
            tool_name="list_workflows", arguments={},
            db=_StubSession(), user_id="u1", tenant_id="t1",
            plan_service=_FakePlanService("business"),
            token_scopes=[],
        )


@pytest.mark.asyncio
async def test_an_oauth2_token_holding_the_tools_scope_may_call_it():
    out = await execute_tool(
        tool_name="evaluate_policy",
        arguments={"policy_id": "p1", "content": "x"},
        db=_StubSession(), user_id="u1", tenant_id="t1",
        plan_service=_FakePlanService("business"),
        token_scopes=["read:policies"],
    )
    assert out["ok"] is True


@pytest.mark.asyncio
async def test_a_tool_that_declares_no_scope_is_closed_to_keys_and_tokens(monkeypatch):
    async def _ok(args, db, user_id, **_):
        return {"ok": True}
    monkeypatch.setitem(tool_executor.TOOL_HANDLERS, "unlisted_tool", _ok)
    monkeypatch.delitem(tool_executor.TOOL_SCOPES, "unlisted_tool", raising=False)
    from mcp_server.scopes import ALL_SCOPES

    for kwargs in ({"api_key": _FakeApiKey(scopes=sorted(ALL_SCOPES))},
                   {"token_scopes": sorted(ALL_SCOPES)}):
        with pytest.raises(ScopeError, match="declares no scope"):
            await execute_tool(tool_name="unlisted_tool", arguments={}, db=_StubSession(),
                               user_id="u1", tenant_id="t1",
                               plan_service=_FakePlanService("enterprise"), **kwargs)
    # A signed-in session is not scope-limited.
    out = await execute_tool(tool_name="unlisted_tool", arguments={}, db=_StubSession(),
                             user_id="u1", tenant_id="t1",
                             plan_service=_FakePlanService("enterprise"))
    assert out["ok"] is True


def test_every_registered_tool_declares_a_scope():
    from mcp_server.tools import BUSINESS_TOOLS, COMMUNITY_TOOLS, ENTERPRISE_TOOLS, TOOL_SCOPES
    from mcp_server.scopes import ALL_SCOPES

    names = {t["name"] for t in list(COMMUNITY_TOOLS) + list(BUSINESS_TOOLS) + list(ENTERPRISE_TOOLS)}
    missing = sorted(n for n in names if not TOOL_SCOPES.get(n))
    assert not missing, ("These MCP tools declare no scope in TOOL_SCOPES, so keys and OAuth2 "
                         f"tokens can't call them: {missing}")
    unknown = sorted({s for n in names for s in TOOL_SCOPES[n]} - ALL_SCOPES)
    assert not unknown, f"TOOL_SCOPES names scopes outside the taxonomy: {unknown}"


@pytest.mark.asyncio
async def test_tools_list_shows_a_token_only_the_tools_its_scopes_allow():
    from mcp_server.protocol import MCPProtocolHandler
    from mcp_server.tools import BUSINESS_TOOLS, COMMUNITY_TOOLS, ENTERPRISE_TOOLS, TOOL_SCOPES

    registry = list(COMMUNITY_TOOLS) + list(BUSINESS_TOOLS) + list(ENTERPRISE_TOOLS)

    async def names(**kwargs):
        h = MCPProtocolHandler(tools_registry=registry, db=_StubSession(), user_id="u1",
                               tenant_id="t1", **kwargs)
        h.plan_service = _FakePlanService("enterprise")
        resp = await h.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        return {t["name"] for t in resp["result"]["tools"]}

    everything = await names()
    oauth = await names(token_scopes=["read:workflows"])
    key = await names(api_key=_FakeApiKey(scopes=["read:workflows"]))
    expected = {n for n in everything if TOOL_SCOPES.get(n) and set(TOOL_SCOPES[n]) <= {"read:workflows"}}
    assert "list_workflows" in oauth and "create_workflow" not in oauth
    assert oauth == key == expected
    assert await names(token_scopes=[]) == set()
