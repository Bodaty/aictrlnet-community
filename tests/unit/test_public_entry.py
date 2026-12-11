"""A workflow's public entry point (G105): anonymous web and email intake.

Every limit fails closed and counts in Postgres; a busy entry answers "busy",
never a 429 or a 500; input over the limits is refused plainly, not truncated;
a result token is a 32-byte secret stored only as its hash; content is purged
24 h later and a failed purge step leaves the submission for the next purge.

Tests that take the ``test_engine`` fixture use the real database (they skip
where there is none and run at the gate). The rest run anywhere: they replace
the database-backed pieces of services.public_entry with in-memory ones.
"""
import hashlib
import json
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from email.utils import getaddresses
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import pytest_asyncio
from fastapi import FastAPI
import httpx

from core import captcha
from core.daily_counters import CounterUnavailable
from services import public_entry
from services.channel_normalizer import ChannelNormalizer, InboundMessage
from services.public_entry import PublicEntry, UploadedImage

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
GIF = b"GIF89a" + b"\x00" * 64
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 64

DECLARATION = {
    "slug": "ask", "channels": ["web", "email"], "email_to": "ask@example.test",
    "per_sender_daily": 10, "global_daily_checks": 1500,
    "max_text_chars": 8000, "max_image_bytes": 5242880, "captcha": "turnstile",
    "src_tags": ["chamber", "linkedin", "institute", "newsletter"],
}


def _entry(**settings) -> PublicEntry:
    return PublicEntry(slug="ask", tenant_id="t-public", workflow_id=str(uuid.uuid4()),
                       declaration=dict(DECLARATION),
                       tenant_settings=dict(settings))


class FakeBackend:
    """In-memory stand-ins for the database-backed pieces: submissions, counters,
    budget, image staging and the run start."""

    def __init__(self, monkeypatch, entry: PublicEntry):
        self.entry = entry
        self.submissions: Dict[uuid.UUID, Dict[str, Any]] = {}
        self.source_hashes: set = set()
        self.counters: Dict[str, Decimal] = {}
        self.runs: List[Dict[str, Any]] = []
        self.staged: List[UploadedImage] = []
        self.replies: List[tuple] = []
        self.budget_error = None
        self.daily_budget = 3.0
        self.counter_error = None

        async def declared_entries():
            return [self.entry]

        async def insert(entry, submission_id, channel, s_hash, token_hash, share_opt_in, source_hash):
            if source_hash and source_hash in self.source_hashes:
                return False
            if source_hash:
                self.source_hashes.add(source_hash)
            self.submissions[submission_id] = {"status": "pending", "sender_hash": s_hash,
                                               "token_hash": token_hash, "channel": channel}
            return True

        async def set_submission(tenant_id, submission_id, **values):
            self.submissions[submission_id].update(values)

        async def bump_if_under(tenant_id, key, amount, limit):
            if self.counter_error:
                raise self.counter_error
            current = self.counters.get(key, Decimal(0))
            if current + amount > limit:
                return False, current
            self.counters[key] = current + amount
            return True, self.counters[key]

        self.bumps: List[str] = []
        self.bump_error = None

        async def bump(tenant_id, key, amount, day=None):
            if self.bump_error:
                raise self.bump_error
            self.bumps.append(key)
            self.counters[key] = self.counters.get(key, Decimal(0)) + amount
            return self.counters[key]

        async def check_budget(tenant_id):
            if self.budget_error:
                raise self.budget_error

        async def daily_budget_usd(tenant_id):
            return self.daily_budget

        async def stage_image(entry, image):
            if not entry.tenant_settings.get("public_entry_service_user_id"):
                return None
            self.staged.append(image)
            return str(uuid.uuid4())

        async def start_run(entry, submission_id, input_data, staged_file_id):
            self.runs.append({"submission_id": submission_id, "input_data": input_data})
            return uuid.uuid4()

        async def send_text(channel_type, recipient_id, text, platform_metadata=None):
            self.replies.append((channel_type, recipient_id, text, platform_metadata))
            return SimpleNamespace(delivered=True, reason=None)

        from services import channel_outbound

        monkeypatch.setattr(public_entry, "_declared_entries", declared_entries)
        monkeypatch.setattr(public_entry, "_insert_submission", insert)
        monkeypatch.setattr(public_entry, "_set_submission", set_submission)
        monkeypatch.setattr(public_entry.daily_counters, "bump_if_under", bump_if_under)
        monkeypatch.setattr(public_entry.daily_counters, "bump", bump)
        monkeypatch.setattr(public_entry.ai_budget, "check_budget", check_budget)
        monkeypatch.setattr(public_entry.ai_budget, "daily_budget_usd", daily_budget_usd)
        monkeypatch.setattr(public_entry, "_stage_image", stage_image)
        monkeypatch.setattr(public_entry, "_start_run", start_run)
        monkeypatch.setattr(channel_outbound, "send_text", send_text)
        monkeypatch.setattr(public_entry, "is_deploy_env", lambda: False)
        monkeypatch.setattr(captcha, "is_deploy_env", lambda: False)
        monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
        monkeypatch.setenv("PUBLIC_ENTRY_SALT", "test-salt")


@pytest.fixture
def backend(monkeypatch):
    return FakeBackend(monkeypatch, _entry())


def _asgi_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


@pytest_asyncio.fixture
async def client(monkeypatch):
    import warnings

    # The in-process transport's peer (127.0.0.1) stands in for our proxy, so the X-Forwarded-For
    # these tests send is read (core.rate_limit trusts it only from TRUSTED_PROXY_CIDRS).
    monkeypatch.setenv("TRUSTED_PROXY_CIDRS", "127.0.0.0/8")

    with warnings.catch_warnings():  # unrelated routers' deprecation warnings on import
        warnings.simplefilter("ignore")
        from api.v1.endpoints.public_entry import router

    from middleware.trusted_proxy import TrustedProxyMiddleware

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.add_middleware(TrustedProxyMiddleware)
    async with _asgi_client(app) as c:
        yield c


async def _post(client, text="Is this a scam?", image=None, ip="203.0.113.7", **form):
    # Always multipart, as the page's FormData is: plain fields as file-less parts.
    files = {k: (None, v) for k, v in {"text": text, "turnstile_token": "tok", **form}.items()}
    if image:
        files["image"] = image
    return await client.post("/api/v1/public/ask/submit", files=files, headers={"X-Forwarded-For": ip})


# ---------------------------------------------------------------- web intake

@pytest.mark.asyncio
async def test_submit_starts_run_and_returns_token(backend):
    result = await public_entry.submit("ask", channel="web", text="Your parcel is held, pay $2",
                                       image=None, sender_key="203.0.113.7", share_opt_in=False)
    assert result.status == "pending"
    assert len(result.token) >= 43
    [run] = backend.runs
    assert run["input_data"]["submission_id"] == str(run["submission_id"])
    assert run["input_data"]["text"] == "Your parcel is held, pay $2"
    [row] = backend.submissions.values()
    assert row["token_hash"] == hashlib.sha256(result.token.encode()).hexdigest()
    assert result.token not in str(row)
    assert row["sender_hash"] == hashlib.sha256(b"test-salt203.0.113.7").hexdigest()


@pytest.mark.asyncio
async def test_submit_route_returns_202_with_token(backend, client):
    resp = await _post(client)
    assert resp.status_code == 202
    assert resp.json()["status"] == "pending" and resp.json()["token"]
    assert len(backend.runs) == 1


@pytest.mark.asyncio
async def test_oversize_text_and_image_rejected_plainly(backend, client):
    resp = await _post(client, text="x" * 8001)
    assert resp.status_code == 413
    assert resp.json() == {"error": "too_long", "limit": 8000}

    six_mb = PNG + b"\x00" * (6 * 1024 * 1024)
    resp = await _post(client, image=("shot.png", six_mb, "image/png"))
    assert resp.status_code == 413
    assert resp.json() == {"error": "image_too_large", "limit": 5242880}

    resp = await _post(client, image=("shot.png", GIF, "image/png"))
    assert resp.status_code == 415
    assert resp.json()["error"] == "unsupported_image"

    resp = await _post(client, text="   ")
    assert resp.status_code == 400
    assert backend.runs == [] and backend.submissions == {}


@pytest.mark.asyncio
async def test_png_jpeg_and_webp_images_are_accepted(monkeypatch, client):
    backend = FakeBackend(monkeypatch, _entry(public_entry_service_user_id="svc-user"))
    for name, data in (("a.png", PNG), ("a.jpg", b"\xff\xd8\xff\xe0" + b"\x00" * 32), ("a.webp", WEBP)):
        resp = await _post(client, text="", image=(name, data, "application/octet-stream"))
        assert resp.status_code == 202, resp.json()
    assert [i.content_type for i in backend.staged] == ["image/png", "image/jpeg", "image/webp"]
    assert backend.runs[0]["input_data"]["image"]["content_type"] == "image/png"


@pytest.mark.asyncio
async def test_image_without_service_user_is_busy_but_text_runs(backend, client):
    resp = await _post(client, image=("a.png", PNG, "image/png"))
    assert resp.status_code == 200 and resp.json()["status"] == "busy"
    assert backend.runs == []
    assert (await _post(client, ip="198.51.100.1")).status_code == 202


@pytest.mark.asyncio
async def test_sender_limit_and_budget_return_busy(backend, client):
    for _ in range(10):
        assert (await _post(client)).status_code == 202
    resp = await _post(client)
    assert resp.status_code == 200
    assert resp.json()["status"] == "busy"
    assert len(backend.runs) == 10

    backend.budget_error = public_entry.ai_budget.AIBudgetExceeded("spent")
    resp = await _post(client, ip="198.51.100.2")
    assert resp.status_code == 200 and resp.json()["status"] == "busy"
    assert len(backend.runs) == 10


@pytest.mark.asyncio
async def test_sender_limit_never_uses_the_redis_limiter(backend, client, monkeypatch):
    from core import rate_limit

    async def forbidden(*a, **k):
        raise AssertionError("public entry limits must not use core/rate_limit")

    monkeypatch.setattr(rate_limit, "check_rate_limit", forbidden)
    monkeypatch.setattr(rate_limit, "enforce_rate_limit", forbidden)
    for _ in range(10):
        await _post(client)
    assert (await _post(client)).json()["status"] == "busy"


@pytest.mark.asyncio
async def test_counter_unavailable_returns_busy(backend):
    backend.counter_error = CounterUnavailable("database down")
    result = await public_entry.submit("ask", channel="web", text="hi", image=None,
                                       sender_key="203.0.113.7", share_opt_in=False)
    assert (result.status, result.reason) == ("busy", "counter_unavailable")
    assert backend.runs == []
    assert [s["status"] for s in backend.submissions.values()] == ["busy"]


@pytest.mark.asyncio
async def test_tenant_daily_checks_cap_returns_busy(monkeypatch):
    backend = FakeBackend(monkeypatch, _entry(public_entry_daily_checks=3))
    statuses = []
    for n in range(4):
        r = await public_entry.submit("ask", channel="web", text="hi", image=None,
                                      sender_key=f"203.0.113.{n}", share_opt_in=False)
        statuses.append((r.status, r.reason))
    assert statuses[:3] == [("pending", None)] * 3
    assert statuses[3] == ("busy", "checks_cap")
    assert len(backend.runs) == 3


@pytest.mark.asyncio
async def test_daily_checks_cap_missing_everywhere_fails_closed(monkeypatch):
    entry = _entry()
    del entry.declaration["global_daily_checks"]
    backend = FakeBackend(monkeypatch, entry)
    r = await public_entry.submit("ask", channel="web", text="hi", image=None,
                                  sender_key="203.0.113.9", share_opt_in=False)
    assert (r.status, r.reason) == ("busy", "config")
    assert backend.runs == []


@pytest.mark.asyncio
async def test_a_tenant_without_an_ai_budget_fails_closed_before_any_count(backend):
    backend.daily_budget = None
    r = await public_entry.submit("ask", channel="web", text="hi", image=None,
                                  sender_key="203.0.113.9", share_opt_in=False)
    assert (r.status, r.reason) == ("busy", "config")
    assert backend.runs == []
    assert backend.counters == {"public:ask:busy:config": Decimal(1)}   # only the trend tick: no sender or checks count


@pytest.mark.asyncio
async def test_an_unreadable_ai_budget_is_busy(backend, monkeypatch):
    async def unreadable(tenant_id):
        raise CounterUnavailable("database down")

    monkeypatch.setattr(public_entry.ai_budget, "daily_budget_usd", unreadable)
    r = await public_entry.submit("ask", channel="web", text="hi", image=None,
                                  sender_key="203.0.113.9", share_opt_in=False)
    assert (r.status, r.reason) == ("busy", "budget")
    assert backend.runs == []


@pytest.mark.asyncio
async def test_declared_entries_are_read_once_a_minute(monkeypatch):
    clock = {"now": 1000.0}
    reads = []

    async def read():
        reads.append(clock["now"])
        return [_entry()]

    public_entry._reset_declared_cache()
    monkeypatch.setattr(public_entry, "_read_declared_entries", read)
    monkeypatch.setattr(public_entry.time, "monotonic", lambda: clock["now"])
    try:
        for _ in range(5):
            assert (await public_entry.find_entry("ask")).slug == "ask"
        assert len(reads) == 1
        clock["now"] += 59
        await public_entry.find_entry("ask")
        assert len(reads) == 1
        clock["now"] += 2
        await public_entry.find_entry("ask")
        assert len(reads) == 2
    finally:
        public_entry._reset_declared_cache()


@pytest.mark.asyncio
async def test_a_failed_declared_entries_read_does_not_poison_the_cache(monkeypatch):
    clock = {"now": 1000.0}
    outcomes = [RuntimeError("database down"), [_entry()]]

    async def read():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    public_entry._reset_declared_cache()
    monkeypatch.setattr(public_entry, "_read_declared_entries", read)
    monkeypatch.setattr(public_entry.time, "monotonic", lambda: clock["now"])
    try:
        with pytest.raises(RuntimeError):
            await public_entry.find_entry("ask")
        assert (await public_entry.find_entry("ask")).slug == "ask"
        assert outcomes == []
    finally:
        public_entry._reset_declared_cache()


@pytest.mark.asyncio
async def test_missing_salt_in_deploy_env_is_busy(backend, monkeypatch):
    monkeypatch.delenv("PUBLIC_ENTRY_SALT")
    monkeypatch.setattr(public_entry, "is_deploy_env", lambda: True)
    r = await public_entry.submit("ask", channel="web", text="hi", image=None,
                                  sender_key="203.0.113.9", share_opt_in=False)
    assert r.status == "busy" and backend.runs == []


@pytest.mark.asyncio
async def test_unknown_or_unopted_slug_is_404(backend, client):
    resp = await client.post("/api/v1/public/nope/submit", data={"text": "hi"})
    assert resp.status_code == 404 and resp.json() == {"error": "unknown_entry"}


@pytest.mark.asyncio
async def test_tenant_must_opt_in_and_one_workflow_per_slug(monkeypatch):
    two = [_entry(), _entry()]

    async def declared():
        return two

    monkeypatch.setattr(public_entry, "_declared_entries", declared)
    with pytest.raises(public_entry.EntryUnavailable):
        await public_entry.find_entry("ask")
    with pytest.raises(public_entry.UnknownEntry):
        await public_entry.find_entry("result")


@pytest.mark.asyncio
async def test_guessed_token_shape_is_404_without_a_lookup(client, monkeypatch):
    async def no_db():
        raise AssertionError("no lookup for a token that cannot be one")

    monkeypatch.setattr(public_entry, "_admin_session", no_db)
    real = secrets.token_urlsafe(32)
    # Only the shape token_urlsafe(32) makes reaches the database: 43 urlsafe characters.
    for token in ("short", "x" * 101, real[:42], real + "A", real[:42] + "~", real[:42] + "."):
        resp = await client.get(f"/api/v1/public/result/{token}")
        assert resp.status_code == 404 and resp.json() == {"error": "expired_or_unknown"}
        resp = await client.post(f"/api/v1/public/result/{token}/feedback", json={"was_scam": True})
        assert resp.status_code == 404


@pytest.mark.asyncio
async def test_result_polling_and_feedback_are_limited_per_address(client, monkeypatch):
    """A cheap per-address limit in front of the token lookups; a polling page that hits it
    keeps polling (the 429 body carries no status)."""
    from api.v1.endpoints import public_entry as routes

    async def pending(token):
        return public_entry.PublicResult(status="pending", result=None)

    async def feedback(token, was_scam, note):
        return None

    monkeypatch.setattr(public_entry, "get_result", pending)
    monkeypatch.setattr(public_entry, "record_feedback", feedback)
    monkeypatch.setattr(routes, "RESULT_LIMIT_PER_MINUTE", 3)
    monkeypatch.setattr(routes, "FEEDBACK_LIMIT_PER_MINUTE", 2)
    ip = f"198.51.100.{secrets.randbelow(200) + 1}"
    token = secrets.token_urlsafe(32)
    codes = [(await client.get(f"/api/v1/public/result/{token}", headers={"X-Forwarded-For": ip})).status_code
             for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    resp = await client.get(f"/api/v1/public/result/{token}", headers={"X-Forwarded-For": ip})
    assert resp.status_code == 429 and "status" not in resp.json()
    codes = [(await client.post(f"/api/v1/public/result/{token}/feedback", json={"was_scam": True},
                                headers={"X-Forwarded-For": ip})).status_code for _ in range(3)]
    assert codes == [204, 204, 429]


@pytest.mark.parametrize("ip,expected", [
    ("203.0.113.7", "203.0.113.7"),
    ("2001:db8:1:2:aaaa:bbbb:cccc:dddd", "2001:db8:1:2::/64"),
    ("2001:db8:1:2::1", "2001:db8:1:2::/64"),
    ("::ffff:203.0.113.7", "203.0.113.7"),
    ("unknown", "unknown"),
])
def test_an_ipv6_sender_is_its_64(ip, expected):
    assert public_entry.sender_network(ip) == expected


@pytest.mark.asyncio
async def test_two_ipv6_addresses_in_one_64_are_one_sender(backend, client, monkeypatch):
    seen = []
    real_submit = public_entry.submit

    async def submit(slug, **kw):
        seen.append(kw["sender_key"])
        return await real_submit(slug, **kw)

    monkeypatch.setattr(public_entry, "submit", submit)
    for ip in ("2001:db8:7:8::1", "2001:db8:7:8:ffff::2"):
        assert (await _post(client, ip=ip)).status_code == 202
    assert seen == ["2001:db8:7:8::/64", "2001:db8:7:8::/64"]


class _ResultDb:
    """The admin session get_result uses: the submission row, then its run's status."""

    def __init__(self, submission, run_status):
        self.submission, self.run_status = submission, run_status
        self.updates, self.commits = [], 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self, stmt):
        sql = str(stmt)
        if sql.startswith("UPDATE"):
            self.updates.append(stmt.compile().params)
            return SimpleNamespace(rowcount=1)
        if "workflow_executions" in sql:
            return SimpleNamespace(scalar_one_or_none=lambda: self.run_status)
        return SimpleNamespace(first=lambda: self.submission)

    async def commit(self):
        self.commits += 1


@pytest.mark.parametrize("run_status,expected", [
    ("failed", "failed"), ("cancelled", "failed"), ("completed", "failed"),
    ("running", "pending"), ("paused", "pending"), ("pending", "pending"), (None, "pending")])
@pytest.mark.asyncio
async def test_a_pending_result_whose_run_failed_reads_failed(monkeypatch, run_status, expected):
    from models.workflow_execution import WorkflowExecutionStatus

    status = WorkflowExecutionStatus(run_status) if run_status else None
    db = _ResultDb(SimpleNamespace(id=uuid.uuid4(), status="pending", result=None, execution_id=uuid.uuid4()), status)
    monkeypatch.setattr(public_entry, "_admin_session", lambda: db)
    got = await public_entry.get_result(secrets.token_urlsafe(32))
    assert got.status == expected and got.result is None
    if expected == "failed":
        assert db.updates and db.updates[0]["status"] == "failed" and db.commits == 1
    else:
        assert db.updates == []


@pytest.mark.asyncio
async def test_a_done_result_never_reads_its_run(monkeypatch):
    db = _ResultDb(SimpleNamespace(id=uuid.uuid4(), status="done", result={"verdict": "x"},
                                   execution_id=uuid.uuid4()), None)

    async def no_run(stmt):
        raise AssertionError("a done submission needs no run lookup")

    monkeypatch.setattr(public_entry, "_admin_session", lambda: db)
    original = db.execute

    async def execute(stmt):
        if "workflow_executions" in str(stmt):
            return await no_run(stmt)
        return await original(stmt)

    db.execute = execute
    got = await public_entry.get_result(secrets.token_urlsafe(32))
    assert got.status == "done" and got.result == {"verdict": "x"}


@pytest.mark.asyncio
async def test_a_reply_landing_between_the_reads_returns_the_verdict(monkeypatch):
    """The row reads pending; the reply step then records the verdict and the run completes
    before the run-status read. The guarded UPDATE matches nothing, so get_result returns what
    the row now holds: done with its verdict, never failed with none."""
    from models.workflow_execution import WorkflowExecutionStatus

    pending = SimpleNamespace(id=uuid.uuid4(), status="pending", result=None, execution_id=uuid.uuid4())
    done = SimpleNamespace(id=pending.id, status="done", result={"verdict": "likely_scam"},
                           execution_id=pending.execution_id)
    db = _ResultDb(pending, WorkflowExecutionStatus("completed"))
    original = db.execute

    async def execute(stmt):
        sql = str(stmt)
        if "workflow_executions" in sql:
            db.submission = done                    # the reply step commits here
        if sql.startswith("UPDATE"):
            db.updates.append(stmt.compile().params)
            return SimpleNamespace(rowcount=0)      # WHERE status = 'pending' no longer matches
        return await original(stmt)

    db.execute = execute
    monkeypatch.setattr(public_entry, "_admin_session", lambda: db)
    got = await public_entry.get_result(secrets.token_urlsafe(32))
    assert got.status == "done" and got.result == {"verdict": "likely_scam"}


# ---------------------------------------------------------------- captcha

class _FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


def _fake_httpx(monkeypatch, outcome):
    calls = []

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, data=None):
            calls.append((url, data))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr(captcha.httpx, "AsyncClient", _Client)
    return calls


@pytest.mark.asyncio
async def test_turnstile_required_in_deploy_env(monkeypatch, backend, client):
    monkeypatch.setattr(captcha, "is_deploy_env", lambda: True)
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is False
    resp = await _post(client)
    assert resp.status_code == 403 and resp.json() == {"error": "captcha_failed"}
    assert backend.runs == [] and backend.submissions == {}

    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "secret")
    monkeypatch.setenv("PUBLIC_ENTRY_ALLOWED_ORIGINS", "https://hitlai.example.test")
    calls = _fake_httpx(monkeypatch, _FakeResponse(200, {"success": True, "hostname": "hitlai.example.test"}))
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is True
    assert calls == [(captcha.SITEVERIFY_URL, {"secret": "secret", "response": "tok", "remoteip": "203.0.113.7"})]

    _fake_httpx(monkeypatch, _FakeResponse(200, {"success": False, "error-codes": ["timeout-or-duplicate"]}))
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is False
    _fake_httpx(monkeypatch, _FakeResponse(500, {}))
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is False
    import httpx
    _fake_httpx(monkeypatch, httpx.ConnectTimeout("slow"))
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is False
    assert await captcha.verify_turnstile("", "203.0.113.7") is False


@pytest.mark.asyncio
async def test_turnstile_skipped_only_outside_deploy_env_without_secret(monkeypatch):
    monkeypatch.setattr(captcha, "is_deploy_env", lambda: False)
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
    assert await captcha.verify_turnstile("", "203.0.113.7") is True


# ---------------------------------------------------------------- email intake

def _email(sender="alice@mail.example.org", to="Ask <ask@example.test>", spf="pass",
           envelope_from="bounce@example.org", dkim="{@example.org : pass}", text="Pay now",
           message_id="<abc@mail.example.org>") -> InboundMessage:
    payload = {
        "from": f"Alice <{sender}>", "to": to, "subject": "Fwd: urgent\r\nBcc: x@evil.test",
        "text": text, "SPF": spf, "dkim": dkim,
        "envelope": json.dumps({"to": [a for _, a in getaddresses([to])], "from": envelope_from}),
        "headers": f"Message-ID: {message_id}\nSubject: Fwd: urgent\n" if message_id else "Subject: x\n",
    }
    return ChannelNormalizer.normalize_email(payload)


@pytest.mark.asyncio
async def test_email_starts_a_run_with_one_line_subject_and_reply_to(backend):
    assert await public_entry.handle_inbound_email(_email()) == "pending"
    [run] = backend.runs
    assert run["input_data"]["reply_to"] == "alice@mail.example.org"
    assert "\n" not in run["input_data"]["subject"] and "\r" not in run["input_data"]["subject"]
    assert backend.replies == []


@pytest.mark.asyncio
async def test_email_without_spf_or_dkim_pass_gets_no_reply_and_no_run(backend):
    assert await public_entry.handle_inbound_email(_email(spf="fail", dkim="{@example.org : fail}")) == "unauthenticated"
    # a pass for some other domain is not a pass for the sender
    assert await public_entry.handle_inbound_email(
        _email(spf="pass", envelope_from="x@attacker.test", dkim="{@attacker.test : pass}")) == "unauthenticated"
    # "pass" inside a domain name is not a result
    assert await public_entry.handle_inbound_email(
        _email(spf="softfail", dkim="{@passport.test : fail}", sender="a@passport.test")) == "unauthenticated"
    assert backend.runs == [] and backend.replies == [] and backend.submissions == {}


@pytest.mark.asyncio
async def test_multi_recipient_sender_rejected(backend):
    for sender in ("a@example.org,b@example.org", "a@example.org; b@example.org", "a b@example.org"):
        msg = _email()
        msg.sender_id = sender
        assert await public_entry.handle_inbound_email(msg) == "rejected"
    assert backend.runs == [] and backend.replies == []


@pytest.mark.asyncio
async def test_duplicate_email_message_id_starts_one_run(backend):
    assert await public_entry.handle_inbound_email(_email()) == "pending"
    assert await public_entry.handle_inbound_email(_email()) == "duplicate"
    assert len(backend.runs) == 1 and backend.replies == []


@pytest.mark.asyncio
async def test_mail_not_to_a_public_entry_is_left_to_the_webhook(backend):
    assert await public_entry.handle_inbound_email(_email(to="support@example.test")) is None


@pytest.mark.asyncio
async def test_busy_email_reply_only_when_the_sender_is_under_its_limit(monkeypatch):
    backend = FakeBackend(monkeypatch, _entry(public_entry_daily_checks=0))
    assert await public_entry.handle_inbound_email(_email()) == "busy"
    assert [r[2] for r in backend.replies] == [public_entry.BUSY_REPLY]
    assert backend.replies[0][3]["subject"].count("\n") == 0
    backend.counter_error = CounterUnavailable("down")
    assert await public_entry.handle_inbound_email(_email(message_id="<other@x>")) == "busy"
    assert len(backend.replies) == 1


@pytest.mark.asyncio
async def test_too_long_email_is_refused_plainly_not_truncated(backend):
    assert await public_entry.handle_inbound_email(_email(text="x" * 9000)) == "rejected"
    assert backend.runs == []
    assert "too long" in backend.replies[0][2]


def test_email_message_id_is_the_header_or_a_stable_hash():
    msg = _email(message_id="<abc@mail.example.org>")
    assert msg.external_message_id == "<abc@mail.example.org>"
    folded = ChannelNormalizer.normalize_email({"from": "a@b.test", "text": "t",
                                                "headers": "Message-ID:\n <long@b.test>\nTo: x\n"})
    assert folded.external_message_id == "<long@b.test>"
    first = _email(message_id=None)
    second = _email(message_id=None)
    assert first.external_message_id == second.external_message_id
    assert len(first.external_message_id) == 64
    assert _email(message_id=None, text="other").external_message_id != first.external_message_id


# ---------------------------------------------------------------- result shape

def test_result_holds_only_the_kept_fields():
    votes = {
        "m1": {"option": "scam", "confidence": 0.9, "reasons": ["urgent payment"], "evidence_quotes": ["pay $2"]},
        "m2": {"option": "scam", "confidence": 0.8, "reasons": ["urgent payment", "odd link"], "evidence_quotes": []},
        "m3": {"option": "uncertain", "confidence": 0.4, "reasons": ["short"], "evidence_quotes": ["hi"]},
    }
    result = public_entry.build_result("Looks like a scam", 0.67, "Don't pay. Call the company.", votes,
                                       decision_option="scam", headline="Likely a scam")
    assert set(result) == {"verdict", "headline", "consensus", "reasons", "what_to_do", "votes"}
    assert result["reasons"] == ["urgent payment", "odd link", "short"]
    assert result["votes"] == {"m1": {"option": "scam", "confidence": 0.9},
                               "m2": {"option": "scam", "confidence": 0.8},
                               "m3": {"option": "uncertain", "confidence": 0.4}}
    assert "pay $2" not in str(result)
    with pytest.raises(ValueError):
        public_entry.build_result("This is safe", 0.9, "", votes, headline="h")


# ---------------------------------------------------------------- purge (no database)

@pytest.mark.asyncio
async def test_purge_hook_failure_stops_before_marking_purged(monkeypatch):
    marked = []

    async def cleared(execution_id):
        return []

    async def deleted(file_id):
        pass

    async def failing_hook(execution_id):
        raise RuntimeError("swarm decisions not cleared")

    class _Recorder:
        async def __aenter__(self):
            marked.append("session")
            raise AssertionError("must not mark a submission purged after a failed step")

        async def __aexit__(self, *a):
            return False

    from services import file_staging

    row = SimpleNamespace(id=uuid.uuid4(), execution_id=uuid.uuid4(), staged_file_id=None, feedback=None)

    async def runs(r):
        return [r.execution_id]

    stopped = []

    async def stop(run_ids):  # stopping the runs is its own step (test_db_purge_holds_against_a_run_still_writing)
        stopped.extend(run_ids)
        return False

    monkeypatch.setattr(public_entry, "_submission_runs", runs)
    monkeypatch.setattr(public_entry, "_stop_runs", stop)
    monkeypatch.setattr(public_entry, "_clear_run_content", cleared)
    monkeypatch.setattr(file_staging, "delete_staged_file", deleted)
    monkeypatch.setattr(public_entry, "_admin_session", lambda: _Recorder())
    monkeypatch.setattr(public_entry, "_purge_hooks", [failing_hook])
    with pytest.raises(RuntimeError):
        await public_entry._purge_one(row)
    assert stopped == [row.execution_id]
    assert marked == []


# ---------------------------------------------------------------- CORS

@pytest.mark.asyncio
async def test_public_cors_only_on_public_routes():
    from starlette.middleware.cors import CORSMiddleware

    from middleware.public_cors import PublicEntryCORSMiddleware

    app = FastAPI()

    @app.get("/api/v1/public/result/x")
    async def pub():
        return {}

    @app.get("/api/v1/workflows")
    async def private():
        return {}

    app.add_middleware(CORSMiddleware, allow_origins=["https://app.example.test"], allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(PublicEntryCORSMiddleware, origins=["https://hitlai.example.test"])
    origin = {"Origin": "https://hitlai.example.test"}
    async with _asgi_client(app) as c:
        r = await c.options("/api/v1/public/result/x", headers={**origin, "Access-Control-Request-Method": "GET"})
        assert r.headers.get("access-control-allow-origin") == "https://hitlai.example.test"
        assert "access-control-allow-credentials" not in r.headers
        r = await c.get("/api/v1/workflows", headers=origin)
    assert "access-control-allow-origin" not in r.headers


# ---------------------------------------------------------------- referral tags and share retention

@pytest.mark.parametrize("channel,raw,expected", [
    ("email", "linkedin", "email"), ("email", None, "email"),
    ("web", None, "direct"), ("web", "", "direct"), ("web", "   ", "direct"),
    ("web", "linkedin", "linkedin"), ("web", "  LinkedIn ", "linkedin"), ("web", "CHAMBER", "chamber"),
    ("web", "facebook", "other"), ("web", "linkedin" + "x" * 30, "other"), ("web", "?", "other"),
    ("web", 5, "other"), ("web", ["linkedin"], "other"), ("web", True, "other"),
])
def test_src_bucket(channel, raw, expected):
    assert public_entry.src_bucket(_entry(), channel, raw) == expected


def test_an_overlong_src_is_other_even_when_the_sentinel_or_the_prefix_is_allowlisted():
    entry = _entry()
    entry.declaration["src_tags"] = ["?", "linkedin"]
    assert public_entry.src_bucket(entry, "web", "x" * 65) == "other"
    assert public_entry.src_bucket(entry, "web", "linkedin" + " " * 10 + "x" * 40) == "other"
    assert public_entry.src_bucket(entry, "web", "?") == "?"


def test_src_tags_are_lowercased_and_invalid_entries_dropped():
    entry = _entry()
    entry.declaration["src_tags"] = [" LinkedIn ", "", "  ", 7, None, "x" * 33, "chamber"]
    assert entry.src_tags == ["linkedin", "chamber"]
    entry.declaration["src_tags"] = "linkedin"
    assert entry.src_tags == []
    del entry.declaration["src_tags"]
    assert entry.src_tags == [] and public_entry.src_bucket(entry, "web", "linkedin") == "other"


@pytest.mark.parametrize("tenant,declared,expected", [
    (None, 90, 90), (30, 90, 30), (None, None, None), (365, None, 365), (1, None, 1),
    (0, 90, None), (366, 90, None), ("90", None, None), (None, "90", None), (True, 90, None),
    (30.0, None, None), (-5, 90, None), (None, 0, None), (None, 400, None),
])
def test_share_retention_days(tenant, declared, expected):
    entry = _entry(**({} if tenant is None else {"public_entry_share_retention_days": tenant}))
    if declared is not None:
        entry.declaration["share_retention_days"] = declared
    assert entry.share_retention_days == expected


@pytest.mark.asyncio
async def test_an_admitted_web_submit_counts_its_referral_tag(backend):
    r = await public_entry.submit("ask", channel="web", text="pay $2", image=None, sender_key="203.0.113.7",
                                  share_opt_in=False, src="LinkedIn")
    assert r.status == "pending"
    assert backend.bumps.count("public:ask:src:linkedin") == 1
    assert not [k for k in backend.bumps if k.startswith("public:ask:src:") and not k.endswith(":linkedin")]
    [row] = backend.submissions.values()
    [run] = backend.runs
    assert "linkedin" not in str(row).lower()
    assert "linkedin" not in str(run["input_data"]).lower() and "src" not in run["input_data"]


@pytest.mark.asyncio
@pytest.mark.parametrize("src,bucket", [(None, "direct"), ("nonsense", "other")])
async def test_untagged_and_unknown_tags_count_as_direct_and_other(backend, src, bucket):
    await public_entry.submit("ask", channel="web", text="hi", image=None, sender_key="203.0.113.7",
                              share_opt_in=False, src=src)
    assert backend.bumps.count(f"public:ask:src:{bucket}") == 1


@pytest.mark.asyncio
async def test_an_email_submit_counts_under_email(backend):
    await public_entry.submit("ask", channel="email", text="hi", image=None, sender_key="a@example.test",
                              share_opt_in=False, source_message_id="m1", subject="s", src="linkedin")
    assert backend.bumps.count("public:ask:src:email") == 1


@pytest.mark.asyncio
async def test_a_busy_submit_bumps_no_src_counter(backend):
    backend.counter_error = CounterUnavailable("db down")
    r = await public_entry.submit("ask", channel="web", text="hi", image=None, sender_key="203.0.113.7",
                                  share_opt_in=False, src="linkedin")
    assert r.status == "busy"
    assert not [k for k in backend.bumps if ":src:" in k]


@pytest.mark.asyncio
async def test_a_src_counter_failure_still_admits(backend):
    backend.bump_error = RuntimeError("counter table down")
    r = await public_entry.submit("ask", channel="web", text="hi", image=None, sender_key="203.0.113.7",
                                  share_opt_in=False, src="linkedin")
    assert r.status == "pending" and len(backend.runs) == 1


@pytest.mark.asyncio
async def test_the_route_passes_the_src_field_and_treats_an_overlong_one_as_unknown(backend, client):
    assert (await _post(client, src="Chamber")).status_code == 202
    assert (await _post(client, src="x" * 65, ip="203.0.113.8")).status_code == 202
    assert (await _post(client, ip="203.0.113.9")).status_code == 202
    assert backend.bumps.count("public:ask:src:chamber") == 1
    assert backend.bumps.count("public:ask:src:other") == 1
    assert backend.bumps.count("public:ask:src:direct") == 1
    assert not [k for k in backend.bumps if k.endswith(":?")]


# ---------------------------------------------------------------- real database

@pytest.fixture
def app_session_maker(test_engine, monkeypatch):
    import core.database as database
    from core.config import get_settings
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    engine = create_async_engine(str(get_settings().DATABASE_URL), poolclass=NullPool,
                                 connect_args={"server_settings": database._SESSION_DEFAULTS})
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(database, "get_session_maker", lambda: maker)
    return maker


@pytest_asyncio.fixture
async def live(app_session_maker, monkeypatch):
    """A tenant opted in to slug "ask-<hex>" with an active declaring workflow; the run
    start is recorded instead of executed."""
    from sqlalchemy import text

    from core import ai_budget
    from models.community_complete import WorkflowDefinition
    from models.tenant import Tenant
    from services.workflow_execution import WorkflowExecutionService

    ai_budget._reset_for_tests()
    public_entry._reset_declared_cache()
    suffix = uuid.uuid4().hex[:8]
    tenant_id, slug = f"test-pe-{suffix}", f"ask-{suffix}"
    started: List[Any] = []

    async def record_start(self, execution_id, agent_id=None):
        started.append(execution_id)

    monkeypatch.setattr(WorkflowExecutionService, "start_execution", record_start)
    monkeypatch.setattr(public_entry, "is_deploy_env", lambda: False)
    monkeypatch.setenv("PUBLIC_ENTRY_SALT", "test-salt")
    decl = {**DECLARATION, "slug": slug, "email_to": f"{slug}@example.test"}
    monkeypatch.setenv("PUBLIC_ENTRY_SLUGS", f"{slug}={tenant_id}")   # the platform binds the slug
    settings = {"daily_ai_budget_usd": 3.0}
    async with app_session_maker() as db:
        db.info["is_admin"] = True
        db.add(Tenant(id=tenant_id, name=tenant_id, display_name=tenant_id, settings=settings))
        wf = WorkflowDefinition(name=f"public {slug}", definition={"nodes": [], "edges": []}, active=True,
                                workflow_metadata={"public_entry": decl}, tenant_id=tenant_id)
        db.add(wf)
        await db.commit()
        workflow_id = wf.id
    ns = SimpleNamespace(tenant_id=tenant_id, slug=slug, workflow_id=workflow_id, started=started,
                         maker=app_session_maker)

    async def set_settings(**values):
        async with app_session_maker() as db:
            db.info["is_admin"] = True
            await db.execute(text("UPDATE tenants SET settings = CAST(:s AS json) WHERE id = :t"),
                             {"s": __import__("json").dumps({**settings, **values}), "t": tenant_id})
            await db.commit()
        public_entry._reset_declared_cache()
        ai_budget._reset_for_tests()

    ns.set_settings = set_settings
    yield ns
    async with app_session_maker() as db:
        db.info["is_admin"] = True
        for stmt in (
            "DELETE FROM public_submissions WHERE tenant_id = :t",
            "DELETE FROM node_executions WHERE execution_id IN (SELECT id FROM workflow_executions WHERE tenant_id = :t)",
            "DELETE FROM workflow_checkpoints WHERE execution_id IN (SELECT id FROM workflow_executions WHERE tenant_id = :t)",
            "DELETE FROM workflow_executions WHERE tenant_id = :t",
            "DELETE FROM workflow_definition_versions WHERE workflow_id IN (SELECT id FROM workflow_definitions WHERE tenant_id = :t)",
            "DELETE FROM workflow_definitions WHERE tenant_id = :t",
            "DELETE FROM daily_counters WHERE tenant_id = :t",
            "DELETE FROM tenants WHERE id = :t",
        ):
            try:
                await db.execute(text(stmt), {"t": tenant_id})
            except Exception:
                await db.rollback()
        await db.commit()
    ai_budget._reset_for_tests()
    public_entry._reset_declared_cache()


async def _submissions(live):
    from sqlalchemy import select

    from models.public_submission import PublicSubmission

    async with live.maker() as db:
        db.info["is_admin"] = True
        return (await db.execute(select(PublicSubmission).where(PublicSubmission.tenant_id == live.tenant_id))).scalars().all()


async def _execution(live, execution_id):
    from sqlalchemy import select

    from models.workflow_execution import WorkflowExecution

    async with live.maker() as db:
        db.info["is_admin"] = True
        return (await db.execute(select(WorkflowExecution).where(WorkflowExecution.id == execution_id))).scalar_one()


@pytest.mark.asyncio
async def test_db_submit_starts_run_and_returns_token(live):
    r = await public_entry.submit(live.slug, channel="web", text="pay $2 now", image=None,
                                  sender_key="203.0.113.7", share_opt_in=False)
    assert r.status == "pending"
    [row] = await _submissions(live)
    assert row.result_token_hash == hashlib.sha256(r.token.encode()).hexdigest()
    assert row.content_expires_at - row.created_at == timedelta(hours=23)
    execution = await _execution(live, row.execution_id)
    assert execution.triggered_by == "public_entry"
    assert execution.input_data["submission_id"] == str(row.id)
    assert live.started == [row.execution_id]


@pytest.mark.asyncio
async def test_db_sender_limit_and_budget_return_busy(live):
    for _ in range(10):
        assert (await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                          sender_key="203.0.113.7", share_opt_in=False)).status == "pending"
    r = await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                  sender_key="203.0.113.7", share_opt_in=False)
    assert r.status == "busy"
    assert len(live.started) == 10
    await live.set_settings(daily_ai_budget_usd=0)
    r = await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                  sender_key="198.51.100.4", share_opt_in=False)
    assert (r.status, r.reason) == ("busy", "budget")
    assert len(live.started) == 10


@pytest.mark.asyncio
async def test_db_sender_limit_holds_with_redis_unconnected(live, monkeypatch):
    from core import cache

    class _Unconnected(cache.RedisCache):
        async def connect(self):
            self._redis_client = None

    monkeypatch.setattr(cache, "_cache", None)
    monkeypatch.setattr(cache, "RedisCache", _Unconnected)
    assert cache.get_connected_client() is None
    for _ in range(10):
        await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                  sender_key="203.0.113.8", share_opt_in=False)
    r = await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                  sender_key="203.0.113.8", share_opt_in=False)
    assert r.status == "busy"
    assert len(live.started) == 10


@pytest.mark.asyncio
async def test_db_counter_unavailable_returns_busy(live, monkeypatch):
    from core import daily_counters

    monkeypatch.setattr(daily_counters, "_UPSERT", "SELECT no_such_column FROM daily_counters")
    r = await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                  sender_key="203.0.113.9", share_opt_in=False)
    assert (r.status, r.reason) == ("busy", "counter_unavailable")
    assert live.started == []


@pytest.mark.asyncio
async def test_db_tenant_daily_checks_cap_returns_busy(live):
    await live.set_settings(public_entry_daily_checks=3)
    results = [await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                         sender_key=f"203.0.113.{n}", share_opt_in=False) for n in range(4)]
    assert [r.status for r in results] == ["pending"] * 3 + ["busy"]
    assert len(live.started) == 3


@pytest.mark.asyncio
async def test_db_checks_cap_busy_bumps_the_trend_counter(live):
    from core import daily_counters

    await live.set_settings(public_entry_daily_checks=1)
    for n in range(3):
        await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                  sender_key=f"203.0.113.{n}", share_opt_in=False)
    assert await daily_counters.read(live.tenant_id, f"public:{live.slug}:busy:checks_cap") == Decimal(2)
    assert await daily_counters.read(live.tenant_id, f"public:{live.slug}:checks") == Decimal(1)


@pytest.mark.asyncio
async def test_db_a_reused_verdict_bumps_the_reuse_counter_once_and_a_fresh_one_does_not(live):
    from core import daily_counters

    for n in (1, 2):
        await public_entry.submit(live.slug, channel="web", text="same", image=None,
                                  sender_key=f"203.0.113.{n}", share_opt_in=False)
    first, second = sorted(await _submissions(live), key=lambda r: r.created_at)
    votes = {"m": {"option": "likely_scam", "confidence": 0.9, "reasons": ["urgent"]}}
    kwargs = dict(verdict="likely_scam", consensus=0.75, what_to_do="Don't pay.", votes=votes,
                  decision_option="likely_scam", headline="Likely a scam.")
    assert await public_entry.record_result(live.tenant_id, str(first.id), **kwargs)
    key = f"public:{live.slug}:reused"
    assert await daily_counters.read(live.tenant_id, key) == Decimal(0)
    assert await public_entry.record_result(live.tenant_id, str(second.id), reused=True, **kwargs)
    assert await public_entry.record_result(live.tenant_id, str(second.id), reused=True, **kwargs) is None
    assert await daily_counters.read(live.tenant_id, key) == Decimal(1)
    rows = {r.id: r for r in await _submissions(live)}
    assert rows[second.id].verdict_reused is True and rows[first.id].verdict_reused is False


@pytest.mark.asyncio
async def test_db_a_reused_row_is_never_a_source_for_another_reuse(live):
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import update

    from models.public_submission import PublicSubmission

    for n in (1, 2):
        await public_entry.submit(live.slug, channel="web", text="same", image=None,
                                  sender_key=f"203.0.113.{n}", share_opt_in=False)
    original, reused = sorted(await _submissions(live), key=lambda r: r.created_at)
    votes = {"m": {"option": "likely_scam", "confidence": 0.9, "reasons": ["urgent"]}}
    kwargs = dict(verdict="likely_scam", consensus=0.75, what_to_do="Don't pay.", votes=votes,
                  decision_option="likely_scam", headline="Likely a scam.")
    assert await public_entry.record_result(live.tenant_id, str(original.id), **kwargs)
    assert await public_entry.record_result(live.tenant_id, str(reused.id), reused=True, **kwargs)
    async with live.maker() as db:
        db.info["is_admin"] = True
        await db.execute(update(PublicSubmission).where(PublicSubmission.id == original.id)
                         .values(content_key="k1", created_at=datetime.now(timezone.utc) - timedelta(hours=23, minutes=50)))
        await db.execute(update(PublicSubmission).where(PublicSubmission.id == reused.id)
                         .values(content_key="k1", created_at=datetime.now(timezone.utc) - timedelta(minutes=5)))
        await db.commit()
    window = datetime.now(timezone.utc) - timedelta(hours=24)
    assert len(await public_entry.recent_results_for_key(live.tenant_id, "k1", since=window, exclude_id=uuid.uuid4())) == 1
    # Once the original ages out of the window, the reused row inside it is not offered.
    tight = datetime.now(timezone.utc) - timedelta(hours=1)
    assert await public_entry.recent_results_for_key(live.tenant_id, "k1", since=tight, exclude_id=uuid.uuid4()) == []


@pytest.mark.asyncio
async def test_db_duplicate_email_message_id_starts_one_run(live, monkeypatch):
    from services import channel_outbound

    async def no_send(*a, **k):
        raise AssertionError("no reply to a duplicate")

    monkeypatch.setattr(channel_outbound, "send_text", no_send)
    msg = _email(to=f"{live.slug}@example.test")
    assert await public_entry.handle_inbound_email(msg) == "pending"
    assert await public_entry.handle_inbound_email(_email(to=f"{live.slug}@example.test")) == "duplicate"
    assert len(live.started) == 1
    assert len(await _submissions(live)) == 1


@pytest.mark.asyncio
async def test_db_result_token_after_purge_and_guessed_token(live):
    r = await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                  sender_key="203.0.113.7", share_opt_in=False)
    other = await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                      sender_key="203.0.113.6", share_opt_in=False)
    [row] = [s for s in await _submissions(live) if s.result_token_hash == hashlib.sha256(r.token.encode()).hexdigest()]
    await public_entry.record_result(live.tenant_id, str(row.id), verdict="Looks like a scam", consensus=1.0,
                                     what_to_do="Don't pay.", votes={"m": {"option": "scam", "confidence": 0.9}},
                                     headline="Likely a scam")
    got = await public_entry.get_result(r.token)
    assert got.status == "done" and got.result["verdict"] == "Looks like a scam"
    assert (await public_entry.get_result(other.token)).result is None

    with pytest.raises(public_entry.UnknownToken):
        await public_entry.get_result(secrets.token_urlsafe(32))
    await public_entry.purge_public_content(now=datetime.now(timezone.utc) + timedelta(hours=25))
    with pytest.raises(public_entry.UnknownToken):
        await public_entry.get_result(r.token)
    with pytest.raises(public_entry.UnknownToken):
        await public_entry.record_feedback(r.token, True, "it was")


@pytest.mark.asyncio
async def test_db_result_of_a_failed_run_is_failed(live):
    from sqlalchemy import text

    r = await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                  sender_key="203.0.113.5", share_opt_in=False)
    [row] = await _submissions(live)
    assert (await public_entry.get_result(r.token)).status == "pending"
    async with live.maker() as db:
        db.info["is_admin"] = True
        await db.execute(text("UPDATE workflow_executions SET status = 'failed' WHERE id = :id"),
                         {"id": row.execution_id})
        await db.commit()
    got = await public_entry.get_result(r.token)
    assert got.status == "failed" and got.result is None
    [row] = await _submissions(live)
    assert row.status == "failed"


@pytest.mark.asyncio
async def test_db_purge_keeps_verdict_and_votes_drops_content(live):
    await live.set_settings(public_entry_share_retention_days=90)

    from models.workflow_execution import NodeExecution

    r = await public_entry.submit(live.slug, channel="web", text="secret scam text", image=None,
                                  sender_key="203.0.113.7", share_opt_in=False)
    await public_entry.submit(live.slug, channel="web", text="share me", image=None,
                              sender_key="203.0.113.5", share_opt_in=True)
    rows = {s.share_opt_in: s for s in await _submissions(live)}
    row = rows[False]
    async with live.maker() as db:
        db.info["is_admin"] = True
        db.add(NodeExecution(execution_id=row.execution_id, node_id="vote", node_type="swarmDecision",
                             inputs={"message": "secret scam text"}, outputs={"votes": {"m": {"evidence_quotes": ["secret"]}}}))
        await db.commit()
    votes = {"m": {"option": "scam", "confidence": 0.9, "reasons": ["urgent"], "evidence_quotes": ["secret"]}}
    await public_entry.record_result(live.tenant_id, str(row.id), verdict="Looks like a scam", consensus=1.0,
                                     what_to_do="Don't pay.", votes=votes, decision_option="scam",
                                     headline="Likely a scam")
    await public_entry.record_feedback(r.token, True, "my bank account number is 123")

    hook_calls = []

    async def hook(execution_id):
        hook_calls.append(execution_id)

    public_entry.register_public_content_purge_hook(hook)
    try:
        assert await public_entry.purge_public_content(now=datetime.now(timezone.utc) + timedelta(hours=25)) == 1
    finally:
        public_entry._purge_hooks.remove(hook)

    after = {s.share_opt_in: s for s in await _submissions(live)}
    assert after[False].status == "purged"
    assert after[False].result["votes"] == {"m": {"option": "scam", "confidence": 0.9}}
    assert after[False].result["verdict"] == "Looks like a scam"
    # The AI's reasons and what the person was told to do go with the purge (Bobby, 1 Dec 2026).
    assert "reasons" not in after[False].result and "what_to_do" not in after[False].result
    assert after[False].feedback == {"was_scam": True}
    assert after[True].status == "pending"
    execution = await _execution(live, row.execution_id)
    assert execution.input_data is None and execution.output_data is None
    assert all(n.inputs is None and n.outputs is None and n.execution_context is None
               for n in execution.node_executions)
    assert execution.context == {}
    assert hook_calls == [str(row.execution_id)]
    kept_exec = await _execution(live, rows[True].execution_id)
    assert kept_exec.input_data["text"] == "share me"


async def _age_submissions(live, days_by_share: Dict[bool, int]):
    from sqlalchemy import update

    from models.public_submission import PublicSubmission

    async with live.maker() as db:
        db.info["is_admin"] = True
        for opted, days in days_by_share.items():
            created = datetime.now(timezone.utc) - timedelta(days=days)
            await db.execute(update(PublicSubmission)
                             .where(PublicSubmission.tenant_id == live.tenant_id,
                                    PublicSubmission.share_opt_in.is_(opted))
                             .values(created_at=created, content_expires_at=created + timedelta(hours=23)))
        await db.commit()


async def _status_by_share(live):
    return {r.share_opt_in: r.status for r in await _submissions(live)}


async def _two_rows(live, days_opted_in, days_not_opted_in=2):
    for n, opted in enumerate((True, False)):
        await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                                  sender_key=f"203.0.113.{n}", share_opt_in=opted)
    await _age_submissions(live, {True: days_opted_in, False: days_not_opted_in})


@pytest.mark.asyncio
async def test_db_opted_in_rows_are_kept_for_the_share_retention_days(live):
    await live.set_settings(public_entry_share_retention_days=90)
    await _two_rows(live, 91)
    await public_entry.purge_public_content()
    assert await _status_by_share(live) == {True: "purged", False: "purged"}


@pytest.mark.asyncio
async def test_db_purge_blanks_the_sender_hash_and_prunes_old_sender_counts(live):
    """Nothing tied to a sender outlives the purge window: the submission's salted sender hash
    is blanked at purge, and per-sender daily counts older than yesterday are deleted (today's
    and yesterday's stay; the sender limit reads today's). Aggregate counts stay."""
    from sqlalchemy import select

    from core.daily_counters import utc_today
    from models.daily_counter import DailyCounter

    await public_entry.submit(live.slug, channel="web", text="pay $2 now", image=None,
                              sender_key="203.0.113.7", share_opt_in=False)
    today = utc_today()
    old = today - timedelta(days=2)
    async with live.maker() as db:
        db.info["is_admin"] = True
        for key, day in ((f"public:{live.slug}:sender:{'a' * 64}", old),
                         (f"public:{live.slug}:sender:{'b' * 64}", today - timedelta(days=1)),
                         (f"public:{live.slug}:checks", old)):
            db.add(DailyCounter(tenant_id=live.tenant_id, counter_key=key, day=day, value=1))
        await db.commit()

    assert await public_entry.purge_public_content(now=datetime.now(timezone.utc) + timedelta(hours=25)) == 1

    [row] = await _submissions(live)
    assert row.status == "purged" and row.sender_hash == ""
    async with live.maker() as db:
        db.info["is_admin"] = True
        left = {(c.counter_key, c.day) for c in (await db.execute(
            select(DailyCounter).where(DailyCounter.tenant_id == live.tenant_id))).scalars()}
    assert (f"public:{live.slug}:sender:{'a' * 64}", old) not in left
    assert (f"public:{live.slug}:sender:{'b' * 64}", today - timedelta(days=1)) in left
    assert (f"public:{live.slug}:checks", old) in left
    assert any(k.startswith(f"public:{live.slug}:sender:") and d == today for k, d in left)


@pytest.mark.asyncio
async def test_db_purge_clears_an_email_submissions_dedupe_key(live):
    """The email dedupe key hashes the sender's address with the email's Message-ID, so whoever
    holds the email could recompute it: the purge clears it, as it blanks the sender hash."""
    r = await public_entry.submit(live.slug, channel="email", text="pay $2 now", image=None,
                                  sender_key="someone@example.test", share_opt_in=False,
                                  source_message_id="<m-1@example.test>", subject="s")
    assert r.status != "busy"
    [row] = await _submissions(live)
    assert row.channel == "email" and row.source_message_hash

    assert await public_entry.purge_public_content(now=datetime.now(timezone.utc) + timedelta(hours=25)) == 1

    [row] = await _submissions(live)
    assert row.status == "purged" and row.source_message_hash is None and row.sender_hash == ""


@pytest.mark.asyncio
async def test_db_purge_drops_what_to_do_and_the_reasons_and_keeps_the_verdict_and_votes(live):
    """What a person was told to do, and the AI's reasons, are not kept past the purge: a workflow
    or a model writes them from the message (Bobby, 1 Dec 2026). The verdict, headline,
    consensus and each vote's option and confidence are."""
    await public_entry.submit(live.slug, channel="web", text="pay $2 now", image=None,
                              sender_key="203.0.113.7", share_opt_in=False)
    [row] = await _submissions(live)
    votes = {"m1": {"option": "scam", "confidence": 0.9, "reasons": ["urgent payment"]},
             "m2": {"option": "scam", "confidence": 0.8, "reasons": []}}
    await public_entry.record_result(live.tenant_id, str(row.id), verdict="Looks like a scam", consensus=1.0,
                                     what_to_do="Call Sam back before you pay.", votes=votes,
                                     decision_option="scam", headline="Likely a scam")
    [row] = await _submissions(live)
    before = dict(row.result)
    assert before["what_to_do"] == "Call Sam back before you pay."
    assert before["reasons"] == ["urgent payment"]

    assert await public_entry.purge_public_content(now=datetime.now(timezone.utc) + timedelta(hours=25)) == 1

    [row] = await _submissions(live)
    assert row.status == "purged"
    assert "what_to_do" not in row.result and "reasons" not in row.result
    assert row.result == {k: v for k, v in before.items() if k not in ("what_to_do", "reasons")}
    assert row.result["votes"] == {"m1": {"option": "scam", "confidence": 0.9},
                                   "m2": {"option": "scam", "confidence": 0.8}}


@pytest.mark.asyncio
async def test_db_purge_holds_against_a_run_still_writing(live):
    """A run that is still running when its submission is purged can write after the purge: its
    final write (workflow_execution._write_final_status) and a step already in flight
    (nodes/executor._persist_node_execution_status) would put the message's content back. The
    purge cancels the run, so its final write is refused, clears it, and leaves the submission
    due; the next purge clears whatever the in-flight step wrote and only then marks it purged."""
    from sqlalchemy import update

    from models.workflow_execution import NodeExecution, WorkflowExecution, WorkflowExecutionStatus
    from services.workflow_execution import final_status_update_statement

    await public_entry.submit(live.slug, channel="web", text="pay $2 now", image=None,
                              sender_key="203.0.113.7", share_opt_in=False)
    [row] = await _submissions(live)
    async with live.maker() as db:
        db.info["is_admin"] = True
        await db.execute(update(WorkflowExecution).where(WorkflowExecution.id == row.execution_id)
                         .values(status=WorkflowExecutionStatus.RUNNING))
        db.add(NodeExecution(execution_id=row.execution_id, node_id="ask-end", node_type="end",
                             inputs={"message": "pay $2 now"}))
        await db.commit()
    await public_entry.record_result(live.tenant_id, str(row.id), verdict="Looks like a scam", consensus=1.0,
                                     what_to_do="Don't pay.", headline="Likely a scam", decision_option="scam",
                                     votes={"m": {"option": "scam", "confidence": 0.9, "reasons": ["urgent"]}})
    later = datetime.now(timezone.utc) + timedelta(hours=25)

    assert await public_entry.purge_public_content(now=later) == 0
    [row] = await _submissions(live)
    assert row.status == "done"
    assert "reasons" not in row.result and "what_to_do" not in row.result
    execution = await _execution(live, row.execution_id)
    assert execution.status == WorkflowExecutionStatus.CANCELLED and execution.input_data is None

    # What the run would write after the purge: its final write is refused, and the step that
    # was in flight lands its output.
    async with live.maker() as db:
        db.info["is_admin"] = True
        late = await db.execute(final_status_update_statement(
            row.execution_id, {"status": WorkflowExecutionStatus.COMPLETED, "output_data": {"reasons": ["urgent"]}}))
        assert late.rowcount == 0
        await db.execute(update(NodeExecution).where(NodeExecution.execution_id == row.execution_id)
                         .values(outputs={"reasons": ["urgent"]}))
        await db.commit()

    assert await public_entry.purge_public_content(now=later) == 1
    [row] = await _submissions(live)
    assert row.status == "purged"
    execution = await _execution(live, row.execution_id)
    assert execution.output_data is None
    assert all(n.inputs is None and n.outputs is None for n in execution.node_executions)


@pytest.mark.asyncio
async def test_db_purge_clears_run_metadata_checkpoints_and_an_unlinked_run(live):
    """The run's metadata and its checkpoints' descriptions are content too; and a run whose
    submission was never linked to it (the process died between creating the run and linking
    it) is found by its trigger's submission id and purged as well."""
    from sqlalchemy import select, update

    from models.public_submission import PublicSubmission
    from models.workflow_execution import WorkflowCheckpoint, WorkflowExecution

    await public_entry.submit(live.slug, channel="web", text="secret scam text", image=None,
                              sender_key="203.0.113.7", share_opt_in=False)
    [linked] = await _submissions(live)
    async with live.maker() as db:
        db.info["is_admin"] = True
        await db.execute(update(WorkflowExecution).where(WorkflowExecution.id == linked.execution_id)
                         .values(execution_metadata={"note": "secret scam text"}))
        db.add(WorkflowCheckpoint(execution_id=linked.execution_id, checkpoint_type="auto",
                                  state_data={"m": "secret"}, description="secret scam text"))
        await db.commit()

    # A second submission whose run was created but never linked.
    await public_entry.submit(live.slug, channel="web", text="another secret", image=None,
                              sender_key="203.0.113.8", share_opt_in=False)
    unlinked = next(s for s in await _submissions(live) if s.id != linked.id)
    orphan_run = unlinked.execution_id
    async with live.maker() as db:
        db.info["is_admin"] = True
        await db.execute(update(PublicSubmission).where(PublicSubmission.id == unlinked.id)
                         .values(execution_id=None))
        await db.commit()

    assert await public_entry.purge_public_content(now=datetime.now(timezone.utc) + timedelta(hours=25)) == 2

    run = await _execution(live, linked.execution_id)
    assert run.execution_metadata is None and run.input_data is None
    async with live.maker() as db:
        db.info["is_admin"] = True
        [cp] = (await db.execute(select(WorkflowCheckpoint).where(
            WorkflowCheckpoint.execution_id == linked.execution_id))).scalars().all()
    assert cp.description is None and cp.state_data == {}
    orphan = await _execution(live, orphan_run)
    assert orphan.input_data is None and orphan.execution_metadata is None


@pytest.mark.asyncio
async def test_db_an_opted_in_row_inside_the_retention_stays_but_an_unshared_one_purges(live):
    await live.set_settings(public_entry_share_retention_days=90)
    await _two_rows(live, 89)
    await public_entry.purge_public_content()
    status = await _status_by_share(live)
    assert status[True] != "purged" and status[False] == "purged"


@pytest.mark.asyncio
async def test_db_lowering_the_setting_purges_older_shares(live):
    await live.set_settings(public_entry_share_retention_days=30)
    await _two_rows(live, 31)
    await public_entry.purge_public_content()
    assert (await _status_by_share(live))[True] == "purged"


@pytest.mark.asyncio
async def test_db_without_a_setting_an_opted_in_row_purges_at_its_content_expiry(live):
    await _two_rows(live, 3)
    await public_entry.purge_public_content()
    assert await _status_by_share(live) == {True: "purged", False: "purged"}


@pytest.mark.asyncio
async def test_db_an_unreadable_entry_lookup_still_purges_shares_past_their_expiry(live, monkeypatch):
    await live.set_settings(public_entry_share_retention_days=90)
    await _two_rows(live, 3)

    async def broken():
        raise RuntimeError("workflow_definitions unreadable")

    monkeypatch.setattr(public_entry, "_read_declared_entries", broken)
    await public_entry.purge_public_content()
    assert await _status_by_share(live) == {True: "purged", False: "purged"}


@pytest.mark.asyncio
async def test_db_another_tenant_cannot_claim_or_block_a_platform_slug(live):
    """Squatting: another tenant declares the same slug and email address on its own active
    workflow and lists the slug in its own settings. The platform binds the slug to one
    tenant, so the squatter's workflow is not an entry, and submits still run (not busy)."""
    from models.community_complete import WorkflowDefinition
    from models.tenant import Tenant

    squatter = f"test-sq-{uuid.uuid4().hex[:8]}"
    decl = {**DECLARATION, "slug": live.slug, "email_to": f"{live.slug}@example.test"}
    async with live.maker() as db:
        db.info["is_admin"] = True
        db.add(Tenant(id=squatter, name=squatter, display_name=squatter,
                      settings={"public_entry_slugs": [live.slug], "daily_ai_budget_usd": 3.0}))
        db.add(WorkflowDefinition(name="squat", definition={"nodes": [], "edges": []}, active=True,
                                  workflow_metadata={"public_entry": decl}, tenant_id=squatter))
        await db.commit()
    public_entry._reset_declared_cache()
    try:
        entry = await public_entry.find_entry(live.slug)
        assert entry.tenant_id == live.tenant_id and entry.workflow_id == str(live.workflow_id)
        found = await public_entry.find_entry_for_addresses([f"{live.slug}@example.test"])
        assert found is not None and found.tenant_id == live.tenant_id
        r = await public_entry.submit(live.slug, channel="web", text="pay $2 now", image=None,
                                      sender_key="203.0.113.7", share_opt_in=False)
        assert r.status == "pending"
    finally:
        from sqlalchemy import text

        async with live.maker() as db:
            db.info["is_admin"] = True
            await db.execute(text("DELETE FROM workflow_definition_versions WHERE workflow_id IN "
                                  "(SELECT id FROM workflow_definitions WHERE tenant_id = :t)"), {"t": squatter})
            await db.execute(text("DELETE FROM workflow_definitions WHERE tenant_id = :t"), {"t": squatter})
            await db.execute(text("DELETE FROM tenants WHERE id = :t"), {"t": squatter})
            await db.commit()
        public_entry._reset_declared_cache()


@pytest.mark.asyncio
async def test_db_a_tenant_setting_alone_never_opens_a_slug(live, monkeypatch):
    """The bound tenant listing the slug in its settings doesn't matter either way: with no
    platform binding there is no entry, whatever the settings say."""
    await live.set_settings(public_entry_slugs=[live.slug])
    monkeypatch.delenv("PUBLIC_ENTRY_SLUGS")
    public_entry._reset_declared_cache()
    with pytest.raises(public_entry.UnknownEntry):
        await public_entry.find_entry(live.slug)


@pytest.mark.parametrize("raw,expected", [
    ("ask=public-scam-check", {"ask": "public-scam-check"}),
    (" ask = public-scam-check , help=t2 ", {"ask": "public-scam-check", "help": "t2"}),
    ("", {}), ("ask", {}), ("=t", {}), ("ask=", {}), ("Bad Slug=t", {}), ("result=t", {}),
    ("ask=t1,ask=t2", {}),                       # one slug bound twice: neither binding holds
])
def test_platform_slug_bindings_parse_strictly(monkeypatch, raw, expected):
    monkeypatch.setenv("PUBLIC_ENTRY_SLUGS", raw)
    assert public_entry.platform_slug_bindings() == expected


@pytest.mark.asyncio
async def test_db_a_busy_run_reads_busy_and_does_not_count_against_the_sender(live):
    """The AI budget ran out after the check was admitted: the submission reads busy (the
    page shows its busy message), stores no result, and gives the sender's check back."""
    from core.daily_counters import read

    r = await public_entry.submit(live.slug, channel="web", text="pay $2 now", image=None,
                                  sender_key="203.0.113.7", share_opt_in=False)
    [row] = await _submissions(live)
    key = f"public:{live.slug}:sender:{row.sender_hash}"
    assert await read(live.tenant_id, key) == 1
    assert await public_entry.record_busy(live.tenant_id, str(row.id), "budget") is True
    assert await read(live.tenant_id, key) == 0
    got = await public_entry.get_result(r.token)
    assert got.status == "busy" and got.result is None
    assert await read(live.tenant_id, f"public:{live.slug}:busy:budget") == 1
    # Only a pending submission turns busy, and only once.
    assert await public_entry.record_busy(live.tenant_id, str(row.id), "budget") is False
    assert await read(live.tenant_id, key) == 0


@pytest.mark.asyncio
async def test_db_a_tagged_submit_counts_the_day_but_stores_no_tag(live):
    from core import daily_counters

    await public_entry.submit(live.slug, channel="web", text="pay now", image=None,
                              sender_key="203.0.113.7", share_opt_in=False, src="LinkedIn")
    assert await daily_counters.read(live.tenant_id, f"public:{live.slug}:src:linkedin") == Decimal(1)
    [row] = await _submissions(live)
    assert "linkedin" not in str(row.__dict__).lower()
    assert "linkedin" not in str((await _execution(live, row.execution_id)).input_data).lower()


@pytest.mark.asyncio
async def test_db_purge_hook_failure_leaves_submission_unpurged(live):
    await public_entry.submit(live.slug, channel="web", text="hi", image=None,
                              sender_key="203.0.113.7", share_opt_in=False)

    async def failing(execution_id):
        raise RuntimeError("swarm decisions not cleared")

    public_entry.register_public_content_purge_hook(failing)
    try:
        assert await public_entry.purge_public_content(now=datetime.now(timezone.utc) + timedelta(hours=25)) == 0
    finally:
        public_entry._purge_hooks.remove(failing)
    [row] = await _submissions(live)
    assert row.status != "purged"
    assert await public_entry.purge_public_content(now=datetime.now(timezone.utc) + timedelta(hours=25)) == 1


def test_staging_accepts_webp_by_its_signature():
    from services import file_staging

    assert "image/webp" in file_staging.ALLOWED_TYPES
    assert file_staging._validate_magic_bytes(WEBP, "image/webp") is True
    assert file_staging._validate_magic_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 8, "image/webp") is False


# ---------------------------------------------------------------- review fixes

def test_display_name_cannot_choose_the_reply_address():
    msg = ChannelNormalizer.normalize_email({
        "from": '"<victim@gmail.example>" <attacker@gmail.example>', "text": "t",
        "headers": "Message-ID: <m@x>\n"})
    assert msg.sender_id == "attacker@gmail.example"
    assert ChannelNormalizer.normalize_email({"from": "Alice <alice@b.test>", "text": "t"}).sender_id == "alice@b.test"
    assert ChannelNormalizer.normalize_email({"from": "alice@b.test", "text": "t"}).sender_id == "alice@b.test"
    for bad in ("a@b.test, c@d.test", "", "no-address-here"):
        assert ChannelNormalizer.normalize_email({"from": bad, "text": "t"}) is None


@pytest.mark.asyncio
async def test_rotating_spoofed_forwarded_hops_does_not_reset_the_sender_limit(backend, client):
    for n in range(10):
        assert (await _post(client, ip=f"198.18.0.{n}, 203.0.113.7")).status_code == 202
    resp = await _post(client, ip="198.18.9.9, 203.0.113.7")
    assert resp.json()["status"] == "busy"
    assert len(backend.runs) == 10


async def _body_limited_app(limit):
    from starlette.requests import Request as StarletteRequest

    from middleware.public_body_limit import PublicBodyLimitMiddleware

    app = FastAPI()
    reached = []

    @app.post("/api/v1/public/ask/submit")
    async def sink(request: StarletteRequest):
        reached.append(len(await request.body()))
        return {"ok": True}

    app.add_middleware(PublicBodyLimitMiddleware, limit=limit)
    return app, reached


@pytest.mark.asyncio
async def test_body_over_the_cap_is_refused_before_it_is_read():
    app, reached = await _body_limited_app(1000)
    async with _asgi_client(app) as c:
        resp = await c.post("/api/v1/public/ask/submit", content=b"x" * 1001)
        assert resp.status_code == 413 and resp.json() == {"error": "too_large", "limit": 1000}
        assert reached == []

        async def chunks():
            for _ in range(10):
                yield b"y" * 300

        resp = await c.post("/api/v1/public/ask/submit", content=chunks())
        assert resp.status_code == 413
        assert reached == []

        resp = await c.post("/api/v1/public/ask/submit", content=b"z" * 900)
        assert resp.status_code == 200 and reached == [900]


def test_default_body_cap_covers_the_largest_valid_submission():
    from middleware.public_body_limit import MAX_PUBLIC_BODY_BYTES

    assert MAX_PUBLIC_BODY_BYTES == 5 * 1024 * 1024 + 8000 * 4 + 64 * 1024


@pytest.mark.asyncio
async def test_form_with_extra_fields_or_files_is_refused(backend, client):
    data = {"text": "hi", "turnstile_token": "t", "a": "1", "b": "2", "c": "3", "d": "4"}
    resp = await client.post("/api/v1/public/ask/submit", data=data, files={"image": ("a.png", PNG, "image/png")})
    assert resp.status_code == 400 and resp.json() == {"error": "bad_form"}
    resp = await client.post("/api/v1/public/ask/submit", data={"text": "hi"})  # urlencoded: not multipart
    assert resp.status_code == 400 and resp.json() == {"error": "bad_form"}
    files = [("image", ("a.png", PNG, "image/png")), ("image2", ("b.png", PNG, "image/png"))]
    resp = await client.post("/api/v1/public/ask/submit", data={"text": "hi"}, files=files)
    assert resp.status_code == 400
    assert backend.runs == []


@pytest.mark.asyncio
async def test_turnstile_hostname_must_be_an_allowed_origin(monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "secret")
    monkeypatch.setattr(captcha, "is_deploy_env", lambda: True)
    monkeypatch.setenv("PUBLIC_ENTRY_ALLOWED_ORIGINS", "https://hitlai.example.test, https://www.hitlai.example.test")
    _fake_httpx(monkeypatch, _FakeResponse(200, {"success": True, "hostname": "www.hitlai.example.test"}))
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is True
    _fake_httpx(monkeypatch, _FakeResponse(200, {"success": True, "hostname": "evil.example.test"}))
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is False
    _fake_httpx(monkeypatch, _FakeResponse(200, {"success": True}))
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is False
    monkeypatch.delenv("PUBLIC_ENTRY_ALLOWED_ORIGINS")
    _fake_httpx(monkeypatch, _FakeResponse(200, {"success": True, "hostname": "hitlai.example.test"}))
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is False  # deploy env, no allowlist


@pytest.mark.asyncio
async def test_same_message_id_from_two_senders_starts_two_runs(backend):
    assert await public_entry.handle_inbound_email(_email(sender="alice@example.org")) == "pending"
    assert await public_entry.handle_inbound_email(
        _email(sender="bob@example.org", message_id="<abc@mail.example.org>")) == "pending"
    assert len(backend.runs) == 2


@pytest.mark.asyncio
async def test_purge_refuses_while_an_installed_editions_hook_is_missing(monkeypatch):
    async def no_db():
        raise AssertionError("nothing may be read or marked without the edition's hook")

    def broken_import(name):
        raise ImportError("hook module failed to import")

    import importlib

    monkeypatch.setattr(public_entry, "_required_hook_owners", lambda: {"business"})
    monkeypatch.setattr(public_entry, "_hook_owners", set())
    monkeypatch.setattr(public_entry, "_purge_hooks", [])
    monkeypatch.setattr(importlib, "import_module", broken_import)
    monkeypatch.setattr(public_entry, "_admin_session", no_db)
    assert await public_entry.purge_public_content() == 0


def _reply_node(parameters=None):
    from nodes.implementations.public_reply_node import PublicReplyNode
    from nodes.models import NodeConfig, NodeType
    return PublicReplyNode(NodeConfig(name="reply", type=NodeType.TASK,
                                      parameters=parameters or {"result_key": "scam_verdict"}))


VERDICT = {"verdict": "Looks like a scam", "headline": "This looks like a scam", "reasons": ["Asks for gift cards"],
           "what_to_do": "Do not reply or pay.", "consensus": 0.8}


def _reply_input(channel="email", **over):
    data = {"submission_id": str(uuid.uuid4()), "channel": channel, "scam_verdict": dict(VERDICT)}
    if channel == "email":
        data["reply_to"] = "person@example.test"
    data.update(over)
    return data


@pytest.fixture
def reply_env(monkeypatch):
    from services import channel_outbound
    calls = {"record": [], "failed": [], "sent": []}
    state = {"pending": True, "delivered": True}

    async def record_result(tenant_id, submission_id, **kw):
        calls["record"].append((tenant_id, submission_id, kw))
        was_pending, state["pending"] = state["pending"], False
        if not was_pending:
            return None
        return public_entry.build_result(kw["verdict"], kw.get("consensus"), kw.get("what_to_do", ""),
                                         kw.get("votes", {}), kw.get("decision_option"), kw.get("extra_reasons"),
                                         headline=kw["headline"])

    async def mark_failed(tenant_id, submission_id):
        calls["failed"].append(submission_id)
        return True

    async def send_text(channel_type, recipient_id, text, platform_metadata=None):
        calls["sent"].append((channel_type, recipient_id, text, platform_metadata))
        return channel_outbound.Delivery(state["delivered"], None if state["delivered"] else "smtp_down")

    async def record_busy(tenant_id, submission_id, reason):
        calls.setdefault("busy", []).append((tenant_id, submission_id, reason))
        was_pending, state["pending"] = state["pending"], False
        return was_pending

    monkeypatch.setattr(public_entry, "record_result", record_result)
    monkeypatch.setattr(public_entry, "mark_failed", mark_failed)
    monkeypatch.setattr(public_entry, "record_busy", record_busy)
    monkeypatch.setattr(channel_outbound, "send_text", send_text)
    return calls, state


@pytest.mark.asyncio
async def test_public_reply_writes_result_and_emails_once(reply_env):
    calls, _ = reply_env
    node, data = _reply_node(), _reply_input("email")
    out = await node.execute(data, {"tenant_id": "t1"})
    assert out["recorded"] is True and out["delivered"] is True
    assert calls["record"][0][2]["verdict"] == "Looks like a scam"
    assert calls["record"][0][2]["extra_reasons"] == ["Asks for gift cards"]
    assert len(calls["sent"]) == 1
    channel, to, text, meta = calls["sent"][0]
    assert (channel, to, meta) == ("email", "person@example.test", {"subject": "Your Ask the Swarm result"})
    assert "Asks for gift cards" in text and "Do not reply or pay." in text
    assert "agents agree" not in text and "%" not in text   # no votes, no agreement line
    assert "We can miss things" in text and "safe" not in text.lower()
    again = await node.execute(data, {"tenant_id": "t1"})
    assert again["recorded"] is False and len(calls["sent"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["web", "email"])
async def test_public_reply_records_busy_when_the_budget_refused_every_vote(reply_env, channel):
    """Busy, not a verdict: no result is stored, nothing is marked failed, and an email
    sender gets the busy reply (once) instead of a result."""
    calls, _ = reply_env
    node, data = _reply_node(), _reply_input(channel, scam_verdict={"busy": "budget"})
    out = await node.execute(data, {"tenant_id": "t1"})
    assert out["recorded"] is False and out["busy"] == "budget"
    assert calls["busy"] == [("t1", data["submission_id"], "budget")]
    assert calls["record"] == [] and calls["failed"] == []
    if channel == "email":
        [(kind, to, text, meta)] = calls["sent"]
        assert (kind, to) == ("email", "person@example.test") and text == public_entry.BUSY_REPLY
    else:
        assert calls["sent"] == []
    again = await node.execute(data, {"tenant_id": "t1"})
    assert again["busy"] == "budget" and len(calls["sent"]) == (1 if channel == "email" else 0)


@pytest.mark.asyncio
async def test_public_reply_web_does_not_email(reply_env):
    calls, _ = reply_env
    out = await _reply_node().execute(_reply_input("web"), {"tenant_id": "t1"})
    assert out["recorded"] is True and out["delivered"] is False
    assert len(calls["record"]) == 1 and calls["sent"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [None, "text", {}, {"verdict": "  ", "headline": "h"}, {"verdict": "v"},
                                 {"verdict": "v", "headline": "  "}])
@pytest.mark.asyncio
async def test_public_reply_invalid_verdict_marks_failed(reply_env, bad):
    calls, _ = reply_env
    data = _reply_input("email", scam_verdict=bad)
    with pytest.raises(ValueError):
        await _reply_node().execute(data, {"tenant_id": "t1"})
    assert calls["failed"] == [data["submission_id"]] and calls["sent"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["verdict", "headline", "what_to_do"])
async def test_public_reply_safe_copy_is_rejected_by_the_real_build_result(monkeypatch, reply_env, field):
    calls, _ = reply_env
    monkeypatch.undo()
    failed = []

    async def mark_failed(tenant_id, submission_id):
        failed.append(submission_id)

    monkeypatch.setattr(public_entry, "mark_failed", mark_failed)
    bad = {**VERDICT, field: "Totally safe"}
    data = _reply_input("web", scam_verdict=bad)
    with pytest.raises(ValueError):
        await _reply_node().execute(data, {"tenant_id": "t1"})
    assert failed == [data["submission_id"]]


def test_build_result_drops_safe_reasons_and_stores_headline():
    votes = {"m": {"option": "scam", "confidence": 0.9, "reasons": ["Looks safe to me", "odd link"]}}
    r = public_entry.build_result("Looks like a scam", 0.5, "Stop.", votes, extra_reasons=["this is SAFE", "gift cards"],
                                  headline="  Likely a scam  ")
    assert r["reasons"] == ["gift cards", "odd link"] and r["headline"] == "Likely a scam"
    assert len(public_entry.build_result("v", None, "", {}, headline="x" * 500)["headline"]) == 200
    for bad in ("", "  ", "All safe", None):
        with pytest.raises(ValueError):
            public_entry.build_result("v", None, "", {}, headline=bad)


@pytest.mark.asyncio
async def test_public_reply_send_exception_does_not_fail_run(reply_env, monkeypatch):
    from services import channel_outbound
    calls, _ = reply_env

    async def boom(*a, **k):
        raise RuntimeError("smtp exploded")

    monkeypatch.setattr(channel_outbound, "send_text", boom)
    out = await _reply_node().execute(_reply_input("email"), {"tenant_id": "t1"})
    assert out["recorded"] is True and out["delivered"] is False and out["delivery_reason"] == "exception"


@pytest.mark.asyncio
async def test_public_reply_email_failure_still_records(reply_env):
    calls, state = reply_env
    state["delivered"] = False
    out = await _reply_node().execute(_reply_input("email"), {"tenant_id": "t1"})
    assert out["recorded"] is True and out["delivered"] is False and out["delivery_reason"] == "smtp_down"
    assert calls["failed"] == []


def test_build_result_scrubs_personal_data_from_extra_and_vote_reasons():
    """Narration and evidence reasons arrive as extra_reasons and are kept forever with
    the verdict, so they get the vote reasons' scrub: emails, URLs or bare domains, and
    7+ digit runs are dropped."""
    extra = ["The link goes to jane-doe.github.io", "Reply to jane@doe.example", "See https://x.test/a",
             "Call 0800 123 4567", "www.pay-now.test asks for money", "Asks for gift cards.",
             "It is safe to ignore"]
    votes = {"a": {"option": "likely_scam", "confidence": 0.9,
                   "reasons": ["Wire to account 12345678", "Urgent deadline."]}}
    out = public_entry.build_result("likely_scam", 1.0, "Don't pay.", votes, "likely_scam", extra,
                                    headline="Likely a scam.")
    assert out["reasons"] == ["Urgent deadline.", "Asks for gift cards."]


def test_build_result_extra_reasons_and_registry():
    r = public_entry.build_result("Looks like a scam", 0.5, "Stop.", {}, extra_reasons=["a", " ", "a", "b"], headline="h")
    assert r["reasons"] == ["a", "b"]
    from nodes.registry import NodeRegistry
    reg = NodeRegistry()
    assert reg._custom_nodes["publicReply"].__name__ == "PublicReplyNode"
    assert reg._custom_nodes["publicEntryPurge"].__name__ == "PublicEntryPurgeNode"


@pytest.mark.asyncio
async def test_public_entry_purge_outputs_counts(monkeypatch):
    from nodes.implementations.public_purge_node import PublicEntryPurgeNode
    from nodes.models import NodeConfig, NodeType
    from services import file_staging

    async def purge_content(now=None):
        return 3

    async def purge_files(now=None):
        return 2

    monkeypatch.setattr(public_entry, "purge_public_content", purge_content)
    monkeypatch.setattr(file_staging, "purge_expired_staged_files", purge_files)
    node = PublicEntryPurgeNode(NodeConfig(name="purge", type=NodeType.TASK))
    assert await node.execute({}, {"tenant_id": "t1"}) == {"purged": 3, "files": 2}


@pytest.mark.asyncio
async def test_public_reply_email_is_rendered_from_the_stored_result(reply_env):
    calls, _ = reply_env
    reasons = ["Looks safe to me", "L" * 600] + [f"reason {i}" for i in range(10)]
    verdict = {**VERDICT, "headline": "H" * 500, "reasons": reasons}
    await _reply_node().execute(_reply_input("email", scam_verdict=verdict), {"tenant_id": "t1"})
    text = calls["sent"][0][2]
    assert "safe" not in text.lower()
    assert "L" * (public_entry._MAX_REASON_CHARS + 1) not in text and "L" * public_entry._MAX_REASON_CHARS in text
    assert "H" * 201 not in text and "H" * 200 in text
    bullets = [l for l in text.splitlines() if l.startswith("- ")]
    assert len(bullets) == public_entry._MAX_REASONS


@pytest.mark.asyncio
async def test_public_reply_email_counts_the_agents_that_agree_from_the_stored_votes(reply_env):
    calls, _ = reply_env
    votes = {"a": {"option": "likely_scam", "confidence": 0.9}, "b": {"option": "likely_scam", "confidence": 0.8},
             "c": {"option": "likely_scam", "confidence": 0.7}, "d": {"option": "suspicious_verify_first"}}
    verdict = {**VERDICT, "verdict": "likely_scam", "votes": votes, "decision_option": "likely_scam"}
    await _reply_node().execute(_reply_input("email", scam_verdict=verdict), {"tenant_id": "t1"})
    text = calls["sent"][0][2]
    assert "3 of 4 agents agree." in text and "%" not in text



@pytest.mark.parametrize("votes,consensus", [
    ({"a": {"option": "likely_scam"}, "b": {"option": "likely_scam"}, "c": {"option": "no_scam_signs"},
      "d": {"option": None}}, 0.0),
    ({"a": {"option": "likely_scam"}, "b": {"option": "no_scam_signs"}}, 0.5),
    ({"a": {"option": "suspicious_verify_first"}, "b": {"option": "likely_scam"}}, 0.0),
])
def test_an_undecided_result_has_no_agreement_line(votes, consensus):
    from nodes.implementations.public_reply_node import render_email_text

    text = render_email_text({"verdict": "suspicious_verify_first", "headline": "We can't confirm this.",
                              "reasons": [], "what_to_do": "Check first.", "votes": votes,
                              "consensus": consensus})
    assert "agents agree" not in text


def test_a_decided_result_keeps_its_agreement_line():
    from nodes.implementations.public_reply_node import render_email_text

    votes = {"a": {"option": "suspicious_verify_first"}, "b": {"option": "suspicious_verify_first"},
             "c": {"option": "suspicious_verify_first"}, "d": {"option": "likely_scam"}}
    text = render_email_text({"verdict": "suspicious_verify_first", "headline": "We can't confirm this.",
                              "reasons": [], "what_to_do": "Check first.", "votes": votes, "consensus": 0.75})
    assert "3 of 4 agents agree." in text


# ---------------------------------------------------------------- weekly review sample

SCAM, NOT_SCAM = ["likely_scam"], ["no_scam_signs"]


@pytest.mark.parametrize("verdict,was_scam,expected", [
    ("no_scam_signs", True, True), ("likely_scam", False, True),
    ("likely_scam", True, False), ("no_scam_signs", False, False),
    ("suspicious_verify_first", True, False), ("suspicious_verify_first", False, False),
    ("no_scam_signs", None, False), (None, True, False)])
def test_feedback_contradicts_the_verdict(verdict, was_scam, expected):
    assert public_entry.contradicts(verdict, was_scam, SCAM, NOT_SCAM) is expected


class _ReviewDb:
    def __init__(self, rows):
        self.rows, self.params = rows, None

    def __call__(self, tenant_id):
        self.tenant_id = tenant_id
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self, stmt, params=None):
        self.sql, self.params = str(stmt), params
        return SimpleNamespace(all=lambda: self.rows)


@pytest.mark.asyncio
async def test_review_sample_holds_ids_and_verdicts_only(monkeypatch):
    from core import daily_counters

    rows = [SimpleNamespace(id=uuid.uuid4(), verdict="likely_scam" if i % 2 else "no_scam_signs",
                            was_scam=(i == 3) if i in (3, 4) else None) for i in range(30)]
    rows[4].was_scam = True                       # "no scam signs", but it was one
    db = _ReviewDb(rows)
    monkeypatch.setattr(daily_counters, "tenant_session", db)
    now = datetime(2026, 11, 30, 14, tzinfo=timezone.utc)
    review = await public_entry.review_sample("t1", scam_verdicts=SCAM, not_scam_verdicts=NOT_SCAM, now=now)
    assert db.tenant_id == "t1" and db.params == {"t": "t1", "since": now - timedelta(days=7)}
    assert "text" not in db.sql.split("FROM")[0] and "reply_to" not in db.sql
    assert review["checked"] == 30 and len(review["sample"]) == 20
    assert len({r["id"] for r in review["sample"]}) == 20
    assert review["contradicted"] == [{"id": str(rows[4].id), "verdict": "no_scam_signs", "was_scam": True}]
    assert all(set(r) == {"id", "verdict", "was_scam"} for r in review["sample"])


@pytest.mark.asyncio
async def test_review_sample_node_needs_a_tenant_and_passes_its_verdicts(monkeypatch):
    from nodes.implementations.public_review_sample_node import PublicEntryReviewSampleNode
    from nodes.models import NodeConfig, NodeType
    from nodes.registry import node_registry

    seen = {}

    async def fake_sample(tenant_id, **kw):
        seen.update(tenant_id=tenant_id, **kw)
        return {"sample": [], "contradicted": [], "checked": 0, "since": "x"}

    monkeypatch.setattr(public_entry, "review_sample", fake_sample)
    node = PublicEntryReviewSampleNode(NodeConfig(id="s", name="sample", type=NodeType.TASK, parameters={
        "scam_verdicts": SCAM, "not_scam_verdicts": NOT_SCAM + [3], "sample_size": True}))
    out = await node.execute({"text": "never read"}, {"tenant_id": "t1"})
    assert out == {"review": {"sample": [], "contradicted": [], "checked": 0, "since": "x"}}
    assert seen == {"tenant_id": "t1", "scam_verdicts": SCAM, "not_scam_verdicts": NOT_SCAM, "sample_size": 20}
    with pytest.raises(ValueError):
        await node.execute({}, {})
    assert node_registry._custom_nodes["publicEntryReviewSample"] is PublicEntryReviewSampleNode


@pytest.mark.asyncio
async def test_db_review_sample_reads_the_weeks_verdicts(live):
    from sqlalchemy import text

    tokens = []
    for i, verdict in enumerate(["likely_scam", "no_scam_signs", "suspicious_verify_first"]):
        r = await public_entry.submit(live.slug, channel="web", text=f"msg {i}", image=None,
                                      sender_key=f"203.0.113.{20 + i}", share_opt_in=False)
        tokens.append(r.token)
    rows = await _submissions(live)
    by_text = sorted(rows, key=lambda s: s.created_at)
    for row, verdict in zip(by_text, ["likely_scam", "no_scam_signs", "suspicious_verify_first"]):
        await public_entry.record_result(live.tenant_id, str(row.id), verdict=verdict, consensus=0.75,
                                         what_to_do="Check first.", votes={}, headline="Headline.")
    await public_entry.record_feedback(tokens[1], True, "")            # contradicts "no scam signs"
    await public_entry.record_feedback(tokens[0], True, "")            # agrees
    async with live.maker() as db:
        db.info["is_admin"] = True
        old = by_text[2].id
        await db.execute(text("UPDATE public_submissions SET created_at = now() - interval '8 days' WHERE id = :id"),
                         {"id": old})
        await db.commit()
    review = await public_entry.review_sample(live.tenant_id, scam_verdicts=SCAM, not_scam_verdicts=NOT_SCAM)
    assert review["checked"] == 2
    assert {r["id"] for r in review["sample"]} == {str(by_text[0].id), str(by_text[1].id)}
    assert review["contradicted"] == [{"id": str(by_text[1].id), "verdict": "no_scam_signs", "was_scam": True}]


def test_content_key_is_salted_and_differs_from_sender_hash(monkeypatch):
    monkeypatch.setenv("PUBLIC_ENTRY_SALT", "test-salt")
    monkeypatch.setattr(public_entry, "is_deploy_env", lambda: False)
    key = public_entry.content_key("some message")
    assert key == hashlib.sha256(b"test-saltcontent:some message").hexdigest()
    assert key != public_entry.sender_hash("some message")
    monkeypatch.setenv("PUBLIC_ENTRY_SALT", "other-salt")
    assert public_entry.content_key("some message") != key


def test_content_key_refuses_without_a_salt_in_a_deploy_env(monkeypatch):
    monkeypatch.delenv("PUBLIC_ENTRY_SALT", raising=False)
    monkeypatch.setattr(public_entry, "is_deploy_env", lambda: True)
    with pytest.raises(public_entry.EntryUnavailable):
        public_entry.content_key("some message")


@pytest.mark.asyncio
async def test_each_busy_reason_bumps_its_own_trend_counter(backend):
    await public_entry.submit("ask", channel="web", text="a", image=None, sender_key="203.0.113.50", share_opt_in=False)
    assert backend.bumps == ["public:ask:src:direct"]            # an admitted check is not a busy refusal

    backend.entry.declaration["per_sender_daily"] = 1
    r = await public_entry.submit("ask", channel="web", text="b", image=None, sender_key="203.0.113.50", share_opt_in=False)
    assert (r.status, r.reason) == ("busy", "sender_limit")

    backend.counter_error = RuntimeError("db down")
    r = await public_entry.submit("ask", channel="web", text="c", image=None, sender_key="203.0.113.51", share_opt_in=False)
    assert r.reason == "counter_unavailable"
    backend.counter_error = None

    backend.budget_error = RuntimeError("over")
    r = await public_entry.submit("ask", channel="web", text="d", image=None, sender_key="203.0.113.52", share_opt_in=False)
    assert r.reason == "budget"
    assert backend.bumps == ["public:ask:src:direct", "public:ask:busy:sender_limit",
                             "public:ask:busy:counter_unavailable",
                             "public:ask:busy:budget"]


@pytest.mark.asyncio
async def test_a_failed_trend_bump_never_changes_the_busy_outcome(backend):
    backend.entry.declaration["per_sender_daily"] = 1
    backend.bump_error = RuntimeError("counter table gone")
    await public_entry.submit("ask", channel="web", text="a", image=None, sender_key="203.0.113.60", share_opt_in=False)
    r = await public_entry.submit("ask", channel="web", text="b", image=None, sender_key="203.0.113.60", share_opt_in=False)
    assert (r.status, r.reason) == ("busy", "sender_limit") and r.token



@pytest.mark.asyncio
async def test_turnstile_action_must_match_when_one_is_expected(monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "secret")
    monkeypatch.setattr(captcha, "is_deploy_env", lambda: True)
    monkeypatch.setenv("PUBLIC_ENTRY_ALLOWED_ORIGINS", "https://hitlai.example.test")
    ok = {"success": True, "hostname": "hitlai.example.test", "action": "quantum-check"}
    _fake_httpx(monkeypatch, _FakeResponse(200, ok))
    assert await captcha.verify_turnstile("tok", "203.0.113.7", expected_action="quantum-check") is True
    _fake_httpx(monkeypatch, _FakeResponse(200, {**ok, "action": "other-form"}))
    assert await captcha.verify_turnstile("tok", "203.0.113.7", expected_action="quantum-check") is False
    _fake_httpx(monkeypatch, _FakeResponse(200, {k: v for k, v in ok.items() if k != "action"}))
    assert await captcha.verify_turnstile("tok", "203.0.113.7", expected_action="quantum-check") is False
    assert await captcha.verify_turnstile("tok", "203.0.113.7") is True   # no action expected
