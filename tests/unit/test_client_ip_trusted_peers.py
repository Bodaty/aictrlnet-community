"""The client address comes from X-Forwarded-For only when the connection is from our own proxy.

uvicorn's own handling trusted every sender ("*" on every start line) and, in 0.25.0, took the
leftmost entry: the one the caller writes. So the sign-in limiter, tenant middleware, rate-limit
keys and audit logs all read an address the caller chose, hosted included. Now uvicorn's handling
is off, and TrustedProxyMiddleware (outermost in every edition) sets ``scope["client"]`` from
the headers only when the socket peer is in TRUSTED_PROXY_CIDRS: networks, or a hostname
("caddy") resolved to its current address on the container's own networks.
"""
import ipaddress
import logging
import socket
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI, Request, WebSocket

from core import trusted_proxy
from core.rate_limit import client_ip
from middleware.trusted_proxy import TrustedProxyMiddleware


def _settings(cidrs, hops=1):
    return patch.object(trusted_proxy, "get_settings",
                        lambda: SimpleNamespace(TRUSTED_PROXY_HOPS=hops, TRUSTED_PROXY_CIDRS=cidrs))


def _client(xff, peer):
    """What the middleware decides: the forwarded client, or the socket peer."""
    return trusted_proxy.forwarded_client(peer, [xff] if xff is not None else []) or peer


@pytest.fixture(autouse=True)
def _fresh_resolution():
    trusted_proxy._reset_trusted_proxies()
    # The container's own compose network, which a proxy found by name must be on.
    with patch.object(trusted_proxy, "_local_networks", lambda: [ipaddress.ip_network("172.18.0.0/16")]):
        yield
    trusted_proxy._reset_trusted_proxies()


_BACKGROUND_REFRESH = trusted_proxy._start_refresh


def _settle(release):
    """Let a held background lookup finish before the test ends, so it can't land in the next."""
    import time as real_time

    release.set()
    deadline = real_time.monotonic() + 5
    while trusted_proxy._refreshing and real_time.monotonic() < deadline:
        real_time.sleep(0.01)
    assert not trusted_proxy._refreshing


@pytest.fixture(autouse=True)
def inline_refresh():
    """Run the background lookup in the calling thread, so a test sees its result (a test of
    the background itself puts _BACKGROUND_REFRESH back)."""
    with patch.object(trusted_proxy, "_start_refresh", trusted_proxy._lookup):
        yield


def _resolves(mapping):
    """getaddrinfo for the names in ``mapping``; any other name fails like an unknown host."""
    def fake(host, *args, **kwargs):
        if host not in mapping or mapping[host] is None:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (mapping[host], 0))]
    return patch.object(trusted_proxy.socket, "getaddrinfo", side_effect=fake)


# --- Through the middleware: what every consumer reads -------------------------------------


def _app():
    app = FastAPI()

    @app.get("/who")
    async def who(request: Request):
        return {"client": request.client.host, "key": client_ip(request), "scheme": request.url.scheme}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_json({"client": websocket.client.host, "scheme": websocket.url.scheme})
        await websocket.close()

    app.add_middleware(TrustedProxyMiddleware)
    return app


async def _who(peer, headers):
    transport = httpx.ASGITransport(app=_app(), client=(peer, 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        return (await c.get("/who", headers=headers)).json()


@pytest.mark.asyncio
async def test_an_untrusted_peer_keeps_its_address_whatever_it_forwards():
    with _settings("10.0.0.0/8"):
        for fake in ("6.6.6.6", "7.7.7.7, 8.8.8.8"):
            seen = await _who("192.168.1.50", {"X-Forwarded-For": fake, "X-Forwarded-Proto": "https"})
            assert seen == {"client": "192.168.1.50", "key": "192.168.1.50", "scheme": "http"}


@pytest.mark.asyncio
async def test_a_trusted_peer_gets_the_hop_its_proxy_appended_and_its_scheme():
    with _settings("10.0.0.0/8"):
        seen = await _who("10.0.0.9", {"X-Forwarded-For": "6.6.6.6, 203.0.113.7", "X-Forwarded-Proto": "https"})
    assert seen == {"client": "203.0.113.7", "key": "203.0.113.7", "scheme": "https"}


@pytest.mark.asyncio
async def test_hosted_trusts_every_peer_and_takes_the_rightmost_hop():
    """Cloud Run's front end appends the real client on the right; the left is the caller's."""
    with _settings("0.0.0.0/0,::/0"):
        seen = await _who("169.254.1.1", {"X-Forwarded-For": "1.2.3.4, 203.0.113.7"})
    assert seen["client"] == "203.0.113.7"


@pytest.mark.asyncio
@pytest.mark.parametrize("peer, expected", [
    ("10.0.0.9", {"client": "203.0.113.7", "scheme": "wss"}),       # our proxy
    ("192.168.1.50", {"client": "192.168.1.50", "scheme": "ws"}),   # anyone else
])
async def test_a_websocket_gets_the_same_address_and_scheme(peer, expected):
    sent = []
    incoming = [{"type": "websocket.connect"}]

    async def receive():
        return incoming.pop(0) if incoming else {"type": "websocket.disconnect", "code": 1000}

    async def send(message):
        sent.append(message)

    scope = {"type": "websocket", "path": "/ws", "raw_path": b"/ws", "root_path": "", "query_string": b"",
             "scheme": "ws", "server": ("testserver", 80), "client": (peer, 50000), "subprotocols": [],
             "headers": [(b"host", b"testserver"), (b"x-forwarded-for", b"6.6.6.6, 203.0.113.7"),
                         (b"x-forwarded-proto", b"https")]}
    with _settings("10.0.0.0/8"):
        await _app()(scope, receive, send)
    import json

    body = next(m for m in sent if m["type"] == "websocket.send")
    assert json.loads(body.get("text") or body["bytes"]) == expected


@pytest.mark.parametrize("scope", [
    {"type": "http", "client": None, "headers": [(b"x-forwarded-for", b"203.0.113.7")]},
    {"type": "http", "client": ("10.0.0.9", 1), "headers": [(b"x-forwarded-for", b"not-an-address")]},
    {"type": "http", "client": ("10.0.0.9", 1), "headers": [(b"x-forwarded-for", b" , ,")]},
    {"type": "http", "client": ("10.0.0.9", 1), "headers": [(b"x-forwarded-for", b"203.0.113.7:4444")]},
    {"type": "http", "client": ("not-an-ip", 1), "headers": [(b"x-forwarded-for", b"203.0.113.7")]},
    {"type": "http", "client": ("10.0.0.9", 1), "headers": [(b"x-forwarded-proto", b"gopher")]},
])
def test_a_malformed_peer_or_entry_keeps_the_socket_peer(scope):
    before = dict(scope)
    with _settings("10.0.0.0/8"):
        TrustedProxyMiddleware._apply(scope)
    assert scope == before


@pytest.mark.asyncio
async def test_a_failure_inside_the_rule_never_fails_the_request():
    with _settings("10.0.0.0/8"), patch("middleware.trusted_proxy.forwarded_client", side_effect=RuntimeError):
        seen = await _who("10.0.0.9", {"X-Forwarded-For": "203.0.113.7"})
    assert seen["client"] == "10.0.0.9"


@pytest.mark.asyncio
async def test_sign_in_is_limited_on_the_real_peer_not_a_forwarded_address(monkeypatch):
    """auth.login keys its per-address limit on request.client, through the real app stack."""
    from fastapi import HTTPException

    from api.v1.endpoints import auth
    from core.app import create_app
    from core.database import get_db

    keys = []

    def record(key):
        keys.append(key)
        raise HTTPException(status_code=429, detail="limited")

    monkeypatch.setattr(auth, "_check_login_rate_limit", record)
    app = create_app()

    async def no_db():
        yield None

    app.dependency_overrides[get_db] = no_db
    transport = httpx.ASGITransport(app=app, client=("192.168.1.50", 50000))
    with _settings("10.0.0.0/8"):
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            for fake in ("6.6.6.6", "7.7.7.7"):
                resp = await c.post("/api/v1/auth/login", data={"username": "a@b.c", "password": "x"},
                                    headers={"X-Forwarded-For": fake})
                assert resp.status_code == 429
    assert keys == ["ip:192.168.1.50", "ip:192.168.1.50"]


# --- The rule itself ------------------------------------------------------------------------


def test_with_no_trusted_proxies_the_header_is_ignored():
    with _settings(""):
        assert _client("6.6.6.6, 203.0.113.7", "10.0.0.9") == "10.0.0.9"


def test_a_hostname_entry_trusts_that_hosts_address_only():
    with _settings("caddy"), _resolves({"caddy": "172.18.0.5"}):
        assert _client("6.6.6.6, 203.0.113.7", "172.18.0.5") == "203.0.113.7"
        assert _client("6.6.6.6, 203.0.113.7", "172.18.0.6") == "172.18.0.6"


def test_a_failed_lookup_keeps_the_last_good_address_and_warns(caplog):
    clock = [1000.0]
    with _settings("caddy"), patch.object(trusted_proxy.time, "monotonic", lambda: clock[0]):
        with _resolves({"caddy": "172.18.0.5"}):
            assert _client("203.0.113.7", "172.18.0.5") == "203.0.113.7"
        clock[0] += trusted_proxy._RESOLVE_EVERY_SECONDS + 1
        with _resolves({"caddy": None}), caplog.at_level(logging.WARNING, logger=trusted_proxy.logger.name):
            # Not "trust nothing": that would make every client Caddy's address and one bucket.
            assert _client("203.0.113.7", "172.18.0.5") == "203.0.113.7"
    assert any("caddy" in r.getMessage() for r in caplog.records)


def test_a_request_never_waits_for_a_first_lookup():
    import threading
    import time as real_time

    release = threading.Event()

    def slow(host, *args, **kwargs):
        release.wait(5)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.18.0.5", 0))]

    try:
        with _settings("caddy"), patch.object(trusted_proxy.socket, "getaddrinfo", side_effect=slow), \
                patch.object(trusted_proxy, "_start_refresh", _BACKGROUND_REFRESH):
            started = real_time.perf_counter()
            assert _client("203.0.113.7", "172.18.0.5") == "172.18.0.5"  # not known yet
            assert real_time.perf_counter() - started < 1.0
    finally:
        _settle(release)


def test_a_lookup_that_never_succeeded_warns_and_trusts_no_one(caplog):
    with _settings("caddy"), _resolves({}), caplog.at_level(logging.WARNING, logger=trusted_proxy.logger.name):
        assert _client("203.0.113.7", "172.18.0.5") == "172.18.0.5"
    assert any("caddy" in r.getMessage() for r in caplog.records)


def test_a_moved_proxy_is_followed_after_the_refresh_interval():
    clock = [1000.0]
    with _settings("caddy"), patch.object(trusted_proxy.time, "monotonic", lambda: clock[0]):
        with _resolves({"caddy": "172.18.0.5"}):
            _client("203.0.113.7", "172.18.0.5")
        clock[0] += trusted_proxy._RESOLVE_EVERY_SECONDS + 1
        with _resolves({"caddy": "172.18.0.9"}):
            assert _client("203.0.113.7", "172.18.0.9") == "203.0.113.7"
            assert _client("203.0.113.7", "172.18.0.5") == "172.18.0.5"


def test_a_slow_refresh_never_holds_up_a_request():
    import threading
    import time as real_time

    clock = [1000.0]
    release = threading.Event()

    def slow(host, *args, **kwargs):
        release.wait(5)
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    with _settings("caddy"), patch.object(trusted_proxy.time, "monotonic", lambda: clock[0]):
        with _resolves({"caddy": "172.18.0.5"}):
            _client("203.0.113.7", "172.18.0.5")
        clock[0] += trusted_proxy._RESOLVE_EVERY_SECONDS + 1
        with patch.object(trusted_proxy.socket, "getaddrinfo", side_effect=slow), \
                patch.object(trusted_proxy, "_start_refresh", _BACKGROUND_REFRESH):
            started = real_time.perf_counter()
            assert _client("203.0.113.7", "172.18.0.5") == "203.0.113.7"
            assert _client("203.0.113.8", "172.18.0.5") == "203.0.113.8"
            assert real_time.perf_counter() - started < 1.0
            _settle(release)


def test_a_name_answered_from_outside_the_containers_networks_is_not_trusted(caplog):
    """With no caddy container, Docker forwards the name upstream: a LAN DNS answer is no proxy."""
    with _settings("caddy"), _resolves({"caddy": "192.168.1.66"}), \
            caplog.at_level(logging.WARNING, logger=trusted_proxy.logger.name):
        assert _client("6.6.6.6", "192.168.1.66") == "192.168.1.66"
    assert any("caddy" in r.getMessage() for r in caplog.records)


def test_with_no_route_table_a_name_is_never_trusted():
    with patch.object(trusted_proxy, "_local_networks", lambda: []), _settings("caddy"), \
            _resolves({"caddy": "172.18.0.5"}):
        assert _client("6.6.6.6", "172.18.0.5") == "172.18.0.5"


def test_the_route_table_gives_the_directly_attached_networks():
    table = (
        "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
        "eth0\t00000000\t010013AC\t0003\t0\t0\t0\t00000000\t0\t0\t0\n"
        "eth0\t000013AC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n"
        "eth1\t0012A8C0\t00000000\t0001\t0\t0\t0\t00FFFFFF\t0\t0\t0\n"
    )
    assert trusted_proxy._parse_route_table(table) == [
        ipaddress.ip_network("172.19.0.0/16"), ipaddress.ip_network("192.168.18.0/24")]


def test_a_bad_entry_is_skipped_not_raised(caplog):
    with _settings("not a network/99, 10.0.0.0/8"), _resolves({}), \
            caplog.at_level(logging.WARNING, logger=trusted_proxy.logger.name):
        assert _client("203.0.113.7", "10.0.0.9") == "203.0.113.7"


def test_the_setting_defaults_to_trusting_no_one():
    from core.config import Settings

    assert Settings.model_fields["TRUSTED_PROXY_CIDRS"].default == ""


def test_a_non_ip_peer_is_never_trusted():
    with _settings("0.0.0.0/0,::/0"):
        assert _client("203.0.113.7", "testclient") == "testclient"


def test_the_gunicorn_worker_turns_uvicorns_proxy_headers_off():
    from core.uvicorn_worker import TrustedProxyUvicornWorker

    assert TrustedProxyUvicornWorker.CONFIG_KWARGS["proxy_headers"] is False


# --- Worker start: names are resolved before the first request ----------------------------


def test_names_resolve_when_the_worker_starts():
    with _settings("caddy"), _resolves({"caddy": "172.18.0.5"}):
        TrustedProxyMiddleware(_app())
    # Nothing resolves any more: the first request still trusts the address found at start.
    with _settings("caddy"), _resolves({}):
        assert _client("6.6.6.6, 203.0.113.7", "172.18.0.5") == "203.0.113.7"


def test_a_lifespan_start_resolves_before_any_request():
    """Starlette builds the middleware stack on its first call, the lifespan startup."""
    from fastapi.testclient import TestClient

    calls = []

    def lookup(host, *args, **kwargs):
        calls.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.18.0.5", 0))]

    with _settings("caddy"), patch.object(trusted_proxy.socket, "getaddrinfo", side_effect=lookup):
        with TestClient(_app()):
            assert calls == ["caddy"]


def test_the_wait_at_start_is_bounded_and_a_request_never_waits():
    import threading
    import time as real_time

    release = threading.Event()

    def slow(host, *args, **kwargs):
        release.wait(5)
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    try:
        with _settings("caddy"), patch.object(trusted_proxy, "_START_WAIT_SECONDS", 0.3), \
                patch.object(trusted_proxy.socket, "getaddrinfo", side_effect=slow):
            started = real_time.perf_counter()
            TrustedProxyMiddleware(_app())
            assert real_time.perf_counter() - started < 1.0
            # The lookup is still running: a request doesn't wait for it, and trusts no one yet.
            started = real_time.perf_counter()
            assert _client("6.6.6.6, 203.0.113.7", "172.18.0.5") == "172.18.0.5"
            assert real_time.perf_counter() - started < 1.0
    finally:
        _settle(release)
