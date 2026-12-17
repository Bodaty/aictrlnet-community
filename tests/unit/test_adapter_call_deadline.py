"""An adapter step's call has a deadline that fires before the step's own cap.

Beast's ledger ingest stalled 5 minutes in its Stripe read (13 Dec 2026) and failed only when the
node's 300 s cap fired: `call_adapter` gave every adapter an httpx timeout of 300 s (the node
parameter "timeout", defaulting to 300) and httpx's limits are per phase, not a total. Now the
call runs under one deadline: the step's "timeout", else the adapter class's
DEFAULT_TIMEOUT_SECONDS, always below the step's cap, and a call that runs past it fails with
AdapterCallError "TIMEOUT". A timeout is retried only by a step that asks for it.
"""
import asyncio
import socket
import threading
import time

import pytest

from adapters.implementations.payment.stripe_adapter import StripeAdapter
from nodes import base_node
from nodes import template_utils
from nodes.base_node import AdapterCallError
from nodes.implementations import adapter_node as adapter_node_module
from nodes.implementations.adapter_node import AdapterNode
from nodes.models import NodeConfig, NodeType


class _Stub:
    """A local HTTP server for the adapter to call: `silent` accepts and never answers,
    `trickle` sends a status line one byte at a time forever, `account_then_silent` answers
    the first request (the adapter's GET /account) and never the second."""

    def __init__(self, mode):
        self.mode = mode
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.conns = []
        self.closed = threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        served = 0
        while not self.closed.is_set():
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.conns.append(conn)
            threading.Thread(target=self._talk, args=(conn, served), daemon=True).start()
            served += 1

    def _talk(self, conn, index):
        try:
            if self.mode == "trickle":
                conn.recv(65536)
                for byte in b"HTTP/1.1 200 OK\r\nX-Slow: " + b"a" * 100000:
                    if self.closed.is_set():
                        return
                    conn.sendall(bytes([byte]))
                    time.sleep(0.3)
            elif self.mode == "account_then_silent":
                while not self.closed.is_set():
                    if not conn.recv(65536):
                        return
                    if index == 0 and not getattr(self, "_answered", False):
                        self._answered = True
                        body = b'{"id": "acct_stub"}'
                        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                                     + str(len(body)).encode() + b"\r\n\r\n" + body)
                    # every later request on any connection goes unanswered
        except OSError:
            return

    def close(self):
        self.closed.set()
        for conn in self.conns:
            try:
                conn.close()
            except OSError:
                pass
        self.sock.close()


@pytest.fixture
def stub_stripe(monkeypatch):
    """The real StripeAdapter, pointed at a stub and given a short default deadline; the registry
    and the credential lookup hand it to call_adapter as they would the real one."""
    made, stubs = [], []

    def use(mode, default_timeout):
        stub = _Stub(mode)
        stubs.append(stub)

        class StubStripe(StripeAdapter):
            DEFAULT_TIMEOUT_SECONDS = default_timeout

            def __init__(self, config):
                super().__init__(config)
                self.base_url = f"http://127.0.0.1:{stub.port}/v1"
                made.append(self)

        monkeypatch.setattr(base_node.adapter_registry, "get_adapter_class", lambda name: StubStripe)
        return made

    async def creds(*args, **kwargs):
        return {"api_key": "sk_test_stub"}

    monkeypatch.setattr(template_utils, "resolve_adapter_credentials", creds)
    yield use
    for stub in stubs:
        stub.close()


def _node(**params):
    return AdapterNode(NodeConfig(id="stripe-fetch", name="Read Stripe Events", type=NodeType.ADAPTER,
                                  parameters={"adapter_id": "stripe", "capability": "list_events", **params}))


async def _call(node):
    """The call, under a guard well below the node's 300 s cap so a missing deadline fails the test
    instead of hanging it."""
    start = time.monotonic()
    with pytest.raises(AdapterCallError) as raised:
        await asyncio.wait_for(node.call_adapter("stripe", "list_events", {}, {"tenant_id": "t"}), 8)
    return raised.value, time.monotonic() - start


async def test_a_server_that_never_answers_fails_the_call_by_its_deadline(stub_stripe):
    made = stub_stripe("silent", 1)          # the adapter's start(): its GET /account never answers
    error, took = await _call(_node())
    assert error.error_code == "TIMEOUT"
    assert "stripe/list_events" in str(error) and "1s" in str(error)
    assert took < 4
    assert made[0].client is None            # shutdown still ran: the client is closed


async def test_a_server_that_trickles_bytes_fails_by_the_deadline_too(stub_stripe):
    stub_stripe("trickle", 2)                # httpx's per-read timeout alone never fires here
    error, took = await _call(_node())
    assert error.error_code == "TIMEOUT"
    assert took < 5


async def test_a_read_that_hangs_after_the_adapter_started_fails_by_the_deadline(stub_stripe):
    stub_stripe("account_then_silent", 1)    # GET /account answers; GET /events never does
    error, took = await _call(_node())
    assert error.error_code == "TIMEOUT"
    assert took < 4


async def test_the_steps_own_timeout_still_sets_the_deadline(stub_stripe):
    stub_stripe("silent", 30)
    error, took = await _call(_node(timeout=1))
    assert error.error_code == "TIMEOUT"
    assert took < 4


class _NoDefault:
    pass


class _Thirty:
    DEFAULT_TIMEOUT_SECONDS = 30


@pytest.mark.parametrize("adapter_class, parameters, node_cap, deadline", [
    (_NoDefault, {}, 300, 270),              # every other adapter: 300, held below the node's cap
    (_Thirty, {}, 300, 30),                  # an adapter that declares its own
    (_Thirty, {"timeout": 123}, 300, 123),   # the step's "timeout" wins
    (_Thirty, {"timeout": 1000}, 300, 270),  # never at or past the node's cap
    (_NoDefault, {}, 6, 5),
    (_Thirty, {"timeout": "x"}, 300, 30),    # an unreadable "timeout" falls back to the default
])
def test_the_deadline_is_below_the_nodes_cap(adapter_class, parameters, node_cap, deadline):
    assert base_node.adapter_deadline(adapter_class, parameters, node_cap) == deadline


@pytest.fixture
def no_sleep(monkeypatch):
    async def fake_sleep(seconds):
        return None
    monkeypatch.setattr(adapter_node_module.asyncio, "sleep", fake_sleep)


def _timeouts(node, monkeypatch, then=None):
    calls = []

    async def fake_call_adapter(**kwargs):
        calls.append(kwargs)
        if then is not None and len(calls) > 1:
            return then
        raise AdapterCallError("stripe/list_events timed out after 30s", "TIMEOUT")

    monkeypatch.setattr(node, "call_adapter", fake_call_adapter)
    return calls


async def test_a_timeout_is_not_retried_unless_the_step_asks(monkeypatch, no_sleep):
    """A timed-out write may have gone out: retrying could send it twice."""
    node = _node(retry_attempts=2)
    calls = _timeouts(node, monkeypatch, then={"events": []})
    with pytest.raises(AdapterCallError):
        await node._call_with_retry("stripe", "list_events", {}, {})
    assert len(calls) == 1


async def test_a_step_that_asks_retries_a_timeout(monkeypatch, no_sleep):
    node = _node(retry_attempts=2, retry_on_error_codes=["TIMEOUT"])
    calls = _timeouts(node, monkeypatch, then={"events": []})
    result, attempts = await node._call_with_retry("stripe", "list_events", {}, {})
    assert result == {"events": []} and attempts == 2 and len(calls) == 2


class _QuickPaidAdapter:
    """A model adapter that answers at once, on the platform's key."""
    DEFAULT_TIMEOUT_SECONDS = 1

    def __init__(self, config):
        self.config = config

    async def start(self):
        return None

    async def handle_request(self, request):
        from adapters.models import AdapterResponse
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data={"content": "answer"}, duration_ms=1)

    async def shutdown(self):
        return None


async def test_a_paid_answer_is_charged_even_when_recording_it_outlasts_the_deadline(monkeypatch):
    """The deadline bounds the call, never the budget: a platform-paid answer that came back is
    always recorded against the tenant, however long the recording takes."""
    from core import ai_budget
    recorded = []

    async def slow_record(tenant_id, cost):
        await asyncio.sleep(1.5)                 # past the adapter's 1 s deadline
        recorded.append((tenant_id, cost))

    async def no_check(tenant_id):
        return None

    async def no_creds(*args, **kwargs):
        return {}

    monkeypatch.setattr(base_node.adapter_registry, "get_adapter_class", lambda name: _QuickPaidAdapter)
    monkeypatch.setattr(template_utils, "resolve_adapter_credentials", no_creds)
    monkeypatch.setattr(template_utils, "pays_a_model_provider", lambda adapter_id: True)
    monkeypatch.setattr(ai_budget, "check_budget", no_check)
    monkeypatch.setattr(ai_budget, "record_platform_spend", slow_record)
    monkeypatch.setattr(ai_budget, "call_cost_usd", lambda adapter_id, request, response: 0.25)
    node = AdapterNode(NodeConfig(id="ask", name="Ask", type=NodeType.ADAPTER,
                                  parameters={"adapter_id": "openai", "capability": "answer"}))

    out = await asyncio.wait_for(node.call_adapter("openai", "answer", {}, {"tenant_id": "t1"}), 8)
    assert out == {"content": "answer"}
    assert recorded == [("t1", 0.25)]
