"""G172: a public entry for a deterministic check, not only the Swarm's text-and-image intake.

- ``inputs``: typed fields (name, email, hostname, text) the platform validates; they go into the run's input.
- ``input_limits``: a daily cap per value of a field (one email address, one checked domain), counted under the
  salted per-sender keys, so the 2-day prune clears them.
- ``ai: false``: the AI-budget gate is skipped only when the bound workflow provably has no AI step (every node of
  an allowed type, every adapter a non-AI catalog adapter named outright); otherwise the entry refuses intake.
- ``result_fields``: enumerated values ``record_values`` stores as the result the page polls.
- ``go``: a counted redirect to a declared https URL, for clicks per option.
"""
import uuid
from decimal import Decimal

import pytest

from services import public_entry
from services.public_entry import PublicEntry, PublicInputRejected

from unit.test_public_entry import FakeBackend, _asgi_client  # noqa: E402

CHECK = {
    "slug": "quantum-check", "channels": ["web"], "per_sender_daily": 5, "global_daily_checks": 300,
    "captcha": "turnstile", "ai": False,
    "inputs": [{"name": "name", "type": "name", "required": True},
               {"name": "email", "type": "email", "required": True},
               {"name": "domain", "type": "hostname", "required": True}],
    "input_limits": {"email": 2, "domain": 10},
    "result_fields": {"website": ["gap", "clean", "unknown"], "email": ["gap", "clean", "unknown"],
                      "both_clean": [True, False]},
    "go": {"basic": "https://hitlai.net/quantum-check/#basic", "review": "https://hitlai.net/quantum-check/#review"},
}
FIELDS = {"name": "Jane Doe", "email": "Jane@Example.com", "domain": "Example.com"}


def _check_entry(no_ai=True, **decl) -> PublicEntry:
    return PublicEntry(slug="quantum-check", tenant_id="t-public", workflow_id=str(uuid.uuid4()),
                       declaration={**CHECK, **decl}, no_ai=no_ai)


@pytest.fixture
def check_backend(monkeypatch):
    return FakeBackend(monkeypatch, _check_entry())


# ---------------------------------------------------------------- inputs

def test_declared_inputs_are_validated_and_cleaned():
    out = public_entry.validate_inputs(_check_entry(), dict(FIELDS))
    assert out == {"name": "Jane Doe", "email": "jane@example.com", "domain": "example.com"}


@pytest.mark.parametrize("field,value", [
    ("name", ""), ("name", "x" * 101), ("email", "not-an-email"), ("email", "a@b"),
    ("domain", "localhost"), ("domain", "https://example.com/path"), ("domain", "exa mple.com"),
    ("domain", "-bad-.com"), ("domain", "a" * 64 + ".com"),
])
def test_a_bad_or_missing_input_is_refused_naming_the_field(field, value):
    with pytest.raises(PublicInputRejected) as e:
        public_entry.validate_inputs(_check_entry(), {**FIELDS, field: value})
    assert e.value.status == 400 and e.value.body == {"error": "bad_input", "field": field}


def test_an_undeclared_field_is_ignored():
    out = public_entry.validate_inputs(_check_entry(), {**FIELDS, "text": "hello", "admin": "1"})
    assert set(out) == {"name", "email", "domain"}


@pytest.mark.asyncio
async def test_a_submission_with_inputs_starts_a_run_with_the_fields(check_backend):
    r = await public_entry.submit("quantum-check", channel="web", text="", image=None, sender_key="203.0.113.0",
                                  share_opt_in=False, fields=dict(FIELDS))
    assert r.status == "pending" and r.token
    run = check_backend.runs[0]["input_data"]
    assert run["fields"] == {"name": "Jane Doe", "email": "jane@example.com", "domain": "example.com"}
    assert run["channel"] == "web" and "text" not in run and "image" not in run


@pytest.mark.asyncio
@pytest.mark.parametrize("deployed", [True, False])
async def test_a_deterministic_run_knows_whether_it_is_a_test(check_backend, monkeypatch, deployed):
    monkeypatch.setattr(public_entry, "is_deploy_env", lambda: deployed)
    await public_entry.submit("quantum-check", channel="web", text="", image=None, sender_key="203.0.113.0",
                              share_opt_in=False, fields=dict(FIELDS))
    assert check_backend.runs[0]["input_data"]["test_mode"] is (not deployed)


# ---------------------------------------------------------------- per-value limits

@pytest.mark.asyncio
async def test_one_email_address_gets_two_checks_a_day(check_backend):
    statuses = []
    for i in range(3):
        r = await public_entry.submit("quantum-check", channel="web", text="", image=None,
                                      sender_key=f"203.0.113.{i}", share_opt_in=False,
                                      fields={**FIELDS, "domain": f"site{i}.com"})
        statuses.append((r.status, r.reason))
    assert statuses == [("pending", None), ("pending", None), ("busy", "input_limit")]


@pytest.mark.asyncio
async def test_one_domain_gets_ten_checks_a_day(check_backend):
    statuses = [(await public_entry.submit("quantum-check", channel="web", text="", image=None,
                                           sender_key=f"198.51.100.{i}", share_opt_in=False,
                                           fields={**FIELDS, "email": f"p{i}@example.org"})).status
                for i in range(11)]
    assert statuses == ["pending"] * 10 + ["busy"]


@pytest.mark.asyncio
async def test_per_value_counts_hold_no_raw_value_and_sit_under_the_pruned_sender_keys(check_backend):
    await public_entry.submit("quantum-check", channel="web", text="", image=None, sender_key="203.0.113.0",
                              share_opt_in=False, fields=dict(FIELDS))
    keys = [k for k in check_backend.counters if ":in:" in k]
    assert len(keys) == 2
    assert all(k.startswith("public:quantum-check:sender:in:") for k in keys)
    assert not any("example.com" in k or "jane" in k for k in keys)


# ---------------------------------------------------------------- ai: false

@pytest.mark.asyncio
async def test_a_verified_no_ai_entry_runs_without_an_ai_budget(check_backend):
    check_backend.daily_budget = None
    check_backend.budget_error = RuntimeError("must not be asked")
    r = await public_entry.submit("quantum-check", channel="web", text="", image=None, sender_key="203.0.113.0",
                                  share_opt_in=False, fields=dict(FIELDS))
    assert r.status == "pending"


@pytest.mark.asyncio
async def test_ai_false_that_is_not_verified_refuses_intake(monkeypatch):
    backend = FakeBackend(monkeypatch, _check_entry(no_ai=False))
    backend.daily_budget = None
    r = await public_entry.submit("quantum-check", channel="web", text="", image=None, sender_key="203.0.113.0",
                                  share_opt_in=False, fields=dict(FIELDS))
    assert (r.status, r.reason) == ("busy", "config") and not backend.runs


NON_AI = {"tls_readiness": "integration", "form_submissions": "integration", "email": "communication"}


def _wf(*nodes):
    return {"nodes": [{"id": f"n{i}", "type": t, "parameters": p} for i, (t, p) in enumerate(nodes)]}


def test_a_workflow_of_allowed_nodes_and_non_ai_adapters_is_no_ai():
    wf = _wf(("start", {}), ("adapter", {"adapter_id": "tls_readiness"}), ("marketingLedger", {"operation": "x"}),
             ("adapter", {"adapter_id": "email"}), ("publicReply", {}), ("decision", {}), ("end", {}))
    assert public_entry.no_ai_problem(wf, NON_AI) is None


@pytest.mark.parametrize("node", [
    ("aiProcess", {}), ("hybrid", {}), ("agentDelegation", {}), ("mcp", {}), ("somethingNew", {}),
    ("adapter", {"adapter_id": "openai"}),                                   # not in the catalog given
    ("adapter", {"adapter_id": "vertex_ai"}),                                # an AI adapter
    ("adapter", {"adapter_id_from": "chosen"}),                              # chosen at run time
    ("adapter", {"adapter_id": "tls_readiness", "fallback_adapter_id": "openai"}),
    ("adapter", {}),
])
def test_any_ai_or_unprovable_node_fails_the_no_ai_check(node):
    catalog = {**NON_AI, "vertex_ai": "ai"}
    assert public_entry.no_ai_problem(_wf(("start", {}), node), catalog)


def test_a_workflow_without_nodes_is_not_proven_no_ai():
    assert public_entry.no_ai_problem({}, NON_AI)


# The proof reads a node the way the engine runs it (workflow_execution.node_config_from_definition):
# parameters, else config, else data, with a nested config flattened in. A node whose adapter the
# engine would resolve differently from what the proof sees is refused.
@pytest.mark.parametrize("node", [
    # no "parameters": the engine runs config's adapter, not the top-level one
    {"type": "adapter", "adapter_id": "email", "config": {"adapter_id": "vertex_ai"}},
    # the engine runs parameters' adapter; the top-level one is never read
    {"type": "adapter", "adapter_id": "email", "parameters": {"adapter_id": "vertex_ai"}},
    # a nested config is flattened into parameters, run-time choice included
    {"type": "adapter", "parameters": {"adapter_id": "email", "config": {"adapter_id_from": "chosen"}}},
    {"type": "adapter", "parameters": {"adapter_id": "email", "config": {"fallback_adapter_id": "vertex_ai"}}},
    # no parameters or config: the engine runs data's adapter
    {"type": "adapter", "data": {"adapter_id": "vertex_ai"}},
    {"type": "adapter", "data": {"config": {"adapter_id": "vertex_ai"}}},
    # an adapter key the engine doesn't read this time, but disagrees with the one it runs
    {"type": "adapter", "parameters": {"adapter_id": "email"}, "config": {"adapter_id": "vertex_ai"}},
    {"type": "adapter", "parameters": {"adapter_id": "email"}, "data": {"adapter_id_from": "chosen"}},
], ids=["config-only", "top-level-vs-parameters", "nested-adapter-id-from", "nested-fallback",
        "data-only", "data-nested-config", "unread-config-disagrees", "unread-data-run-time-choice"])
def test_an_adapter_the_engine_resolves_differently_fails_the_no_ai_check(node):
    catalog = {**NON_AI, "vertex_ai": "ai"}
    assert public_entry.no_ai_problem({"nodes": [{"id": "s", "type": "start"}, {"id": "a", **node}]}, catalog)


def test_the_free_check_templates_shape_still_proves_no_ai():
    """Labels in data beside the adapter's parameters, as the shipped templates have them."""
    wf = {"nodes": [
        {"id": "s", "type": "start", "data": {"label": "Start", "description": "d"},
         "parameters": {"required_inputs": ["domain"]}},
        {"id": "a", "type": "adapter", "data": {"label": "TLS", "description": "d"},
         "parameters": {"adapter_id": "tls_readiness", "capability": "check", "output_key": "tls"}},
        {"id": "m", "type": "adapter", "data": {"label": "Mail"},
         "parameters": {"adapter_id": "email", "capability": "send", "config": {"timeout_seconds": 30}}},
        {"id": "e", "type": "end", "data": {"label": "End"}, "parameters": {}},
    ]}
    assert public_entry.no_ai_problem(wf, NON_AI) is None


# ---------------------------------------------------------------- result fields

@pytest.mark.asyncio
async def test_record_values_stores_only_declared_values(monkeypatch):
    stored = {}

    async def store(tenant_id, submission_id, result):
        stored.update(result)
        return True

    monkeypatch.setattr(public_entry, "_store_result", store)
    entry = _check_entry()
    out = await public_entry.record_values(entry, "t-public", str(uuid.uuid4()),
                                           {"website": "gap", "email": "clean", "both_clean": False})
    assert out == stored == {"values": {"website": "gap", "email": "clean", "both_clean": False}}


@pytest.mark.parametrize("values", [
    {"website": "gap", "email": "clean"},                                     # missing a field
    {"website": "gap", "email": "clean", "both_clean": False, "domain": "example.com"},  # extra field
    {"website": "OK", "email": "clean", "both_clean": False},                 # undeclared value
    {"website": "gap", "email": "clean", "both_clean": "no"},
])
def test_record_values_refuses_anything_else(values):
    with pytest.raises(ValueError):
        public_entry.build_values(_check_entry(), values)


# ---------------------------------------------------------------- counted redirect

@pytest.mark.asyncio
async def test_go_counts_the_click_and_redirects_to_the_declared_url(check_backend):
    from fastapi import FastAPI
    from api.v1.endpoints.public_entry import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    async with _asgi_client(app) as c:
        r = await c.get("/api/v1/public/quantum-check/go/basic", headers={"X-Forwarded-For": "203.0.113.7"})
        assert r.status_code == 302 and r.headers["location"] == "https://hitlai.net/quantum-check/#basic"
        assert (await c.get("/api/v1/public/quantum-check/go/other")).status_code == 404
        assert (await c.get("/api/v1/public/nope/go/basic")).status_code == 404
    assert check_backend.counters["public:quantum-check:go:basic"] == Decimal(1)


def test_only_https_go_targets_are_kept():
    entry = _check_entry(go={"a": "https://hitlai.net/x", "b": "http://hitlai.net/x", "c": "javascript:alert(1)",
                             "d": "//evil.example", "BAD KEY": "https://hitlai.net/y"})
    assert entry.go_targets == {"a": "https://hitlai.net/x"}


# ---------------------------------------------------------------- the web route

@pytest.mark.asyncio
async def test_the_web_route_takes_the_declared_fields(check_backend):
    from fastapi import FastAPI
    from api.v1.endpoints.public_entry import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    files = {k: (None, v) for k, v in {**FIELDS, "turnstile_token": "tok"}.items()}
    async with _asgi_client(app) as c:
        r = await c.post("/api/v1/public/quantum-check/submit", files=files, headers={"X-Forwarded-For": "203.0.113.7"})
        assert r.status_code == 202, r.text
        bad = {**files, "email": (None, "nope")}
        r = await c.post("/api/v1/public/quantum-check/submit", files=bad, headers={"X-Forwarded-For": "203.0.113.8"})
        assert r.status_code == 400 and r.json() == {"error": "bad_input", "field": "email"}
    assert check_backend.runs[0]["input_data"]["fields"]["domain"] == "example.com"


# ---------------------------------------------------------------- real database (skips where there is none)

import pytest_asyncio  # noqa: E402

from unit.test_public_entry import app_session_maker  # noqa: E402,F401  (fixture)


@pytest_asyncio.fixture
async def live_check(app_session_maker, monkeypatch):  # noqa: F811
    """A tenant with NO AI budget, bound to slug "qc-<hex>", whose workflow declares ai: false; two catalog
    adapters of its own, one integration and one AI. ``make(nodes)`` writes the workflow."""
    from sqlalchemy import text
    from types import SimpleNamespace

    from core import ai_budget
    from models.community_complete import Adapter, WorkflowDefinition
    from models.tenant import Tenant
    from services.workflow_execution import WorkflowExecutionService

    ai_budget._reset_for_tests()
    public_entry._reset_declared_cache()
    suffix = uuid.uuid4().hex[:8]
    tenant_id, slug = f"test-qc-{suffix}", f"qc-{suffix}"
    plain, ai = f"test_plain_{suffix}", f"test_ai_{suffix}"
    started = []

    async def record_start(self, execution_id, agent_id=None):
        started.append(execution_id)

    monkeypatch.setattr(WorkflowExecutionService, "start_execution", record_start)
    monkeypatch.setattr(public_entry, "is_deploy_env", lambda: False)
    monkeypatch.setenv("PUBLIC_ENTRY_SALT", "test-salt")
    monkeypatch.setenv("PUBLIC_ENTRY_SLUGS", f"{slug}={tenant_id}")
    async with app_session_maker() as db:
        db.info["is_admin"] = True
        db.add(Tenant(id=tenant_id, name=tenant_id, display_name=tenant_id, settings={}))
        for name, category in ((plain, "integration"), (ai, "ai")):
            db.add(Adapter(name=name, category=category, version="1", adapter_metadata={"adapter_type": name}))
        await db.commit()

    async def make(adapter):
        nodes = [{"id": "s", "type": "start"}, {"id": "a", "type": "adapter", "parameters": {"adapter_id": adapter}},
                 {"id": "r", "type": "publicReply", "parameters": {"values_key": "answer"}}, {"id": "e", "type": "end"}]
        async with app_session_maker() as db:
            db.info["is_admin"] = True
            await db.execute(text("DELETE FROM workflow_definitions WHERE tenant_id = :t"), {"t": tenant_id})
            db.add(WorkflowDefinition(name=f"qc {slug}", definition={"nodes": nodes, "edges": []}, active=True,
                                      workflow_metadata={"public_entry": {**CHECK, "slug": slug}},
                                      tenant_id=tenant_id))
            await db.commit()
        public_entry._reset_declared_cache()

    yield SimpleNamespace(tenant_id=tenant_id, slug=slug, plain=plain, ai=ai, make=make, started=started,
                          maker=app_session_maker)
    async with app_session_maker() as db:
        db.info["is_admin"] = True
        for stmt, args in (
            ("DELETE FROM public_submissions WHERE tenant_id = :t", {"t": tenant_id}),
            ("DELETE FROM node_executions WHERE execution_id IN (SELECT id FROM workflow_executions WHERE tenant_id = :t)", {"t": tenant_id}),
            ("DELETE FROM workflow_checkpoints WHERE execution_id IN (SELECT id FROM workflow_executions WHERE tenant_id = :t)", {"t": tenant_id}),
            ("DELETE FROM workflow_executions WHERE tenant_id = :t", {"t": tenant_id}),
            ("DELETE FROM workflow_definition_versions WHERE workflow_id IN (SELECT id FROM workflow_definitions WHERE tenant_id = :t)", {"t": tenant_id}),
            ("DELETE FROM workflow_definitions WHERE tenant_id = :t", {"t": tenant_id}),
            ("DELETE FROM daily_counters WHERE tenant_id = :t", {"t": tenant_id}),
            ("DELETE FROM adapters WHERE name IN (:a, :b)", {"a": plain, "b": ai}),
            ("DELETE FROM tenants WHERE id = :t", {"t": tenant_id}),
        ):
            try:
                await db.execute(text(stmt), args)
            except Exception:
                await db.rollback()
        await db.commit()
    ai_budget._reset_for_tests()
    public_entry._reset_declared_cache()


@pytest.mark.asyncio
async def test_a_no_ai_workflow_runs_with_no_ai_budget_and_stores_its_values(live_check):
    await live_check.make(live_check.plain)
    entry = await public_entry.find_entry(live_check.slug)
    assert entry.no_ai is True
    r = await public_entry.submit(live_check.slug, channel="web", text="", image=None, sender_key="203.0.113.0",
                                  share_opt_in=False, fields=dict(FIELDS))
    assert r.status == "pending" and len(live_check.started) == 1
    from sqlalchemy import select
    from models.public_submission import PublicSubmission

    async with live_check.maker() as db:
        db.info["is_admin"] = True
        sub = (await db.execute(select(PublicSubmission).where(PublicSubmission.tenant_id == live_check.tenant_id))).scalar_one()
    stored = await public_entry.record_values(entry, live_check.tenant_id, str(sub.id),
                                              {"website": "gap", "email": "unknown", "both_clean": False})
    assert stored == {"values": {"website": "gap", "email": "unknown", "both_clean": False}}
    got = await public_entry.get_result(r.token)
    assert got.status == "done" and got.result == stored
    assert await public_entry.record_values(entry, live_check.tenant_id, str(sub.id),
                                            {"website": "clean", "email": "clean", "both_clean": True}) is None


@pytest.mark.asyncio
async def test_a_workflow_with_an_ai_adapter_refuses_intake_without_a_budget(live_check):
    await live_check.make(live_check.ai)
    entry = await public_entry.find_entry(live_check.slug)
    assert entry.no_ai is False
    r = await public_entry.submit(live_check.slug, channel="web", text="", image=None, sender_key="203.0.113.0",
                                  share_opt_in=False, fields=dict(FIELDS))
    assert (r.status, r.reason) == ("busy", "config") and not live_check.started


# ---------------------------------------------------------------- publicReply, values mode

def _values_node():
    from nodes.implementations.public_reply_node import PublicReplyNode
    from nodes.models import NodeConfig, NodeType

    return PublicReplyNode(NodeConfig(name="record", type=NodeType.TASK, parameters={"values_key": "answer"}))


@pytest.mark.asyncio
async def test_public_reply_records_declared_values(check_backend, monkeypatch):
    calls = []

    async def store(tenant_id, submission_id, result):
        calls.append((tenant_id, submission_id, result))
        return True

    monkeypatch.setattr(public_entry, "_store_result", store)
    sid = str(uuid.uuid4())
    out = await _values_node().execute(
        {"submission_id": sid, "entry_slug": "quantum-check", "channel": "web",
         "answer": {"website": "clean", "email": "gap", "both_clean": False}},
        {"tenant_id": "t-public"})
    assert out["recorded"] is True and out["values"] == {"website": "clean", "email": "gap", "both_clean": False}
    assert calls == [("t-public", sid, {"values": {"website": "clean", "email": "gap", "both_clean": False}})]


@pytest.mark.asyncio
async def test_public_reply_marks_the_submission_failed_for_undeclared_values(check_backend, monkeypatch):
    failed = []

    async def mark_failed(tenant_id, submission_id):
        failed.append(submission_id)

    monkeypatch.setattr(public_entry, "mark_failed", mark_failed)
    sid = str(uuid.uuid4())
    with pytest.raises(ValueError):
        await _values_node().execute(
            {"submission_id": sid, "entry_slug": "quantum-check", "channel": "web",
             "answer": {"website": "OK", "email": "gap", "both_clean": False}},
            {"tenant_id": "t-public"})
    assert failed == [sid]


@pytest.mark.asyncio
async def test_public_reply_refuses_values_for_an_entry_of_another_tenant(check_backend, monkeypatch):
    failed = []

    async def mark_failed(tenant_id, submission_id):
        failed.append(submission_id)

    monkeypatch.setattr(public_entry, "mark_failed", mark_failed)
    with pytest.raises(ValueError):
        await _values_node().execute(
            {"submission_id": str(uuid.uuid4()), "entry_slug": "quantum-check", "channel": "web",
             "answer": {"website": "clean", "email": "gap", "both_clean": False}},
            {"tenant_id": "someone-else"})


# ---------------------------------------------------------------- aliases, recipient domains, the 80% alert

def test_email_aliases_count_as_one_address():
    norm = public_entry.normalized_email
    assert norm("Jane.Doe+check@GMail.com") == norm("janedoe@gmail.com") == norm("jane.doe@googlemail.com")
    assert norm("jane+x@example.com") == "jane@example.com"
    assert norm("jane.doe@example.com") == "jane.doe@example.com"   # dots matter outside Gmail


@pytest.mark.asyncio
async def test_plus_tags_and_gmail_dots_share_the_per_address_limit(check_backend):
    statuses = [(await public_entry.submit("quantum-check", channel="web", text="", image=None,
                                           sender_key=f"203.0.113.{i}", share_opt_in=False,
                                           fields={**FIELDS, "email": email, "domain": f"site{i}.com"})).reason
                for i, email in enumerate(["j.doe@gmail.com", "jdoe+1@gmail.com", "J.D.O.E+2@googlemail.com"])]
    assert statuses == [None, None, "input_limit"]


@pytest.mark.asyncio
async def test_one_recipient_domain_has_a_daily_cap(monkeypatch):
    FakeBackend(monkeypatch, _check_entry(per_email_domain_daily=3))
    statuses = [(await public_entry.submit("quantum-check", channel="web", text="", image=None,
                                           sender_key=f"198.51.100.{i}", share_opt_in=False,
                                           fields={**FIELDS, "email": f"p{i}@mail.example.org",
                                                   "domain": f"site{i}.com"})).reason
                for i in range(4)]
    assert statuses == [None, None, None, "input_limit"]


@pytest.mark.asyncio
async def test_crossing_80_percent_of_the_daily_cap_logs_one_alert(monkeypatch, caplog):
    import logging
    FakeBackend(monkeypatch, _check_entry(global_daily_checks=5, input_limits={}, per_sender_daily=50))
    with caplog.at_level(logging.WARNING, logger=public_entry.logger.name):
        for i in range(5):
            await public_entry.submit("quantum-check", channel="web", text="", image=None,
                                      sender_key=f"192.0.2.{i}", share_opt_in=False,
                                      fields={**FIELDS, "email": f"q{i}@example.net"})
    alerts = [r for r in caplog.records if public_entry.CAP_ALERT in r.getMessage()]
    assert len(alerts) == 1 and "quantum-check" in alerts[0].getMessage()
    assert "example.net" not in alerts[0].getMessage()


def test_the_captcha_action_is_declared():
    assert _check_entry(captcha_action="quantum-check").captcha_action == "quantum-check"
    assert _check_entry().captcha_action is None
    assert _check_entry(captcha_action="bad action!").captcha_action is None


@pytest.mark.asyncio
async def test_exempt_consumer_mail_domains_skip_the_recipient_domain_cap(monkeypatch):
    FakeBackend(monkeypatch, _check_entry(per_email_domain_daily=2, per_email_domain_exempt=["gmail.com", "Outlook.com"]))
    reasons = [(await public_entry.submit("quantum-check", channel="web", text="", image=None,
                                          sender_key=f"198.51.100.{i}", share_opt_in=False,
                                          fields={**FIELDS, "email": email, "domain": f"site{i}.com"})).reason
               for i, email in enumerate(["a@gmail.com", "b@googlemail.com", "c@gmail.com", "d@outlook.com",
                                          "e@outlook.com", "f@outlook.com", "g@corp.test", "h@corp.test",
                                          "i@corp.test"])]
    assert reasons == [None] * 8 + ["input_limit"]


def test_the_exempt_list_is_cleaned():
    e = _check_entry(per_email_domain_exempt=[" Gmail.com ", 5, "", "googlemail.com"])
    assert e.per_email_domain_exempt == {"gmail.com"}   # googlemail.com counts as gmail.com
