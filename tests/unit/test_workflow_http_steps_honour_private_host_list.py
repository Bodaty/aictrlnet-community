"""Workflow steps that call a URL the workflow author typed reach a host the operator listed.

History (12 Dec 2026, platform gap G186): an outside check on Beast had to probe a practice's
server over Tailscale (a 100.64.0.0/10 address). The webhook adapter's health_check, the api_call
node, the notification node's webhook channel and the data_source node take their URL from the
workflow definition, yet they used the strict pair (validate_outbound_url, pin_outbound_client),
which the operator's OUTBOUND_PRIVATE_HOSTS_ALLOWED never opens. Every probe came back
"unhealthy" with the guard's own refusal. Hosts a user types belong on the user-destination pair
(validate_user_destination, pin_user_client): public addresses, or a private host:port the
operator listed. Metadata, link-local, multicast and unspecified addresses stay refused even when
listed, and an unlisted private or CGNAT address is refused at the check and again at connect.

Also: a listed host at a CGNAT address was refused at connect, because _pin_validator_listed fell
through to is_global for any address _is_blocked_ip didn't flag.

Caught building the outside check, no Trello card. A recording transport answers; nothing leaves
the host.
"""

import ipaddress

import httpx
import pytest

import core.ssrf as ssrf
from adapters.implementations.communication.webhook_adapter import WebhookAdapter
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest
from nodes.implementations.api_call_node import APICallNode
from nodes.implementations.data_source_node import DataSourceNode
from nodes.implementations.notification_node import NotificationNode
from nodes.models import NodeConfig, NodeType

ENV = "OUTBOUND_PRIVATE_HOSTS_ALLOWED"
NAME = "probe.tailnet.test"
CGNAT = "100.96.238.120"
LAN_NAME = "nas.lan.test"
LAN = "10.1.10.50"
URL = f"https://{NAME}:8443/api/v1/health"


@pytest.fixture(autouse=True)
def unlisted(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


@pytest.fixture
def wire(monkeypatch):
    """NAME resolves to a tailnet address and LAN_NAME to a LAN one, for the check and the pin.
    Requests land on a recording transport, which answers 200."""
    import httpx_secure

    answers = {NAME: CGNAT, LAN_NAME: LAN}
    sent = []
    monkeypatch.setattr(ssrf, "_resolve", lambda host: {answers[host]} if host in answers else set())

    async def pin_resolve(self, request, hostname, port):
        return answers.get(hostname, "127.0.0.1")

    monkeypatch.setattr(httpx_secure._SSRFProtectionHook, "_resolve", pin_resolve)

    async def handle_async(self, request):
        sent.append({"host": request.url.host, "port": request.url.port,
                     "sni": request.extensions.get("sni_hostname")})
        return httpx.Response(200, json={"status": "ok"}, request=request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)
    return sent


# --- the connect-time decision ---------------------------------------------

def test_a_listed_host_and_port_at_a_tailnet_address_is_allowed_at_connect(monkeypatch):
    monkeypatch.setenv(ENV, f"{NAME}:8443")
    assert ssrf._pin_validator_listed(NAME, ipaddress.ip_address(CGNAT), 8443) is True


def test_a_tailnet_address_is_refused_at_connect_unless_its_host_and_port_are_listed(monkeypatch):
    assert ssrf._pin_validator_listed(NAME, ipaddress.ip_address(CGNAT), 8443) is False
    monkeypatch.setenv(ENV, f"{NAME}:8443")
    assert ssrf._pin_validator_listed(NAME, ipaddress.ip_address(CGNAT), 443) is False
    assert ssrf._pin_validator_listed("other.tailnet.test", ipaddress.ip_address(CGNAT), 8443) is False


def test_metadata_stays_refused_at_connect_when_listed(monkeypatch):
    monkeypatch.setenv(ENV, f"{NAME}:80")
    assert ssrf._pin_validator_listed(NAME, ipaddress.ip_address("169.254.169.254"), 80) is False


# --- the four steps ----------------------------------------------------------

async def _health_check(url):
    adapter = WebhookAdapter(AdapterConfig(name="webhook", category=AdapterCategory.COMMUNICATION))
    await adapter.initialize()
    try:
        response = await adapter._handle_health_check(
            AdapterRequest(capability="health_check", parameters={"url": url, "timeout": 5}))
    finally:
        await adapter.shutdown()
    return response.data


async def _api_call(url):
    node = APICallNode(NodeConfig(id="probe", name="probe", type=NodeType.TASK,
                                  parameters={"url": url, "method": "GET"}))
    return await node.execute({}, {})


async def _notify_webhook(url):
    node = NotificationNode(NodeConfig(id="notify", name="notify", type=NodeType.TASK,
                                       parameters={"channel": "webhook"}))
    out = await node._send_webhook([{"url": url}], {"subject": "s", "body": "b"})
    return out["results"][0]


async def _data_source(url):
    node = DataSourceNode(NodeConfig(id="source", name="source", type=NodeType.TASK,
                                     parameters={"source_type": "api", "url": url, "method": "GET"}))
    return await node._load_from_api()


@pytest.mark.asyncio
async def test_health_check_reaches_a_listed_tailnet_host(wire, monkeypatch):
    monkeypatch.setenv(ENV, f"{NAME}:8443")
    data = await _health_check(URL)
    assert data["healthy"] is True, data
    assert wire == [{"host": CGNAT, "port": 8443, "sni": NAME}]


@pytest.mark.asyncio
@pytest.mark.parametrize("listing", [None, f"{NAME}:443", "other.tailnet.test:8443"])
async def test_health_check_refuses_an_unlisted_tailnet_host(wire, monkeypatch, listing):
    if listing:
        monkeypatch.setenv(ENV, listing)
    data = await _health_check(URL)
    assert data["healthy"] is False
    assert wire == []


@pytest.mark.asyncio
async def test_api_call_reaches_a_listed_host_and_refuses_it_unlisted(wire, monkeypatch):
    with pytest.raises(Exception):
        await _api_call(URL)
    assert wire == []
    monkeypatch.setenv(ENV, f"{NAME}:8443")
    await _api_call(URL)
    assert wire == [{"host": CGNAT, "port": 8443, "sni": NAME}]


@pytest.mark.asyncio
async def test_notification_webhook_reaches_a_listed_lan_host_and_refuses_it_unlisted(wire, monkeypatch):
    lan_url = f"http://{LAN_NAME}:8080/hook"
    assert (await _notify_webhook(lan_url))["success"] is False
    assert wire == []
    monkeypatch.setenv(ENV, f"{LAN_NAME}:8080")
    assert (await _notify_webhook(lan_url))["success"] is True
    assert wire == [{"host": LAN, "port": 8080, "sni": LAN_NAME}]


@pytest.mark.asyncio
async def test_data_source_reaches_a_listed_host_and_refuses_it_unlisted(wire, monkeypatch):
    with pytest.raises(Exception):
        await _data_source(URL)
    assert wire == []
    monkeypatch.setenv(ENV, f"{NAME}:8443")
    await _data_source(URL)
    assert wire == [{"host": CGNAT, "port": 8443, "sni": NAME}]


@pytest.mark.asyncio
@pytest.mark.parametrize("step", [_health_check, _api_call, _notify_webhook, _data_source])
async def test_no_step_reaches_metadata_even_when_listed(wire, monkeypatch, step):
    monkeypatch.setenv(ENV, "169.254.169.254:80, metadata.google.internal:80")
    for url in ("http://169.254.169.254/latest/meta-data", "http://metadata.google.internal/"):
        try:
            out = await step(url)
        except Exception:
            continue
        assert out.get("healthy") is not True and out.get("success") is not True, out
    assert wire == []


def test_the_four_steps_stay_on_the_user_destination_pair():
    """A step that goes back to validate_outbound_url / pin_outbound_client loses the operator's list
    again; one that drops the pin connects wherever DNS answers after the check."""
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src"
    for rel in ("adapters/implementations/communication/webhook_adapter.py",
                "nodes/implementations/api_call_node.py",
                "nodes/implementations/notification_node.py",
                "nodes/implementations/data_source_node.py"):
        text = (src / rel).read_text()
        assert "validate_outbound_url" not in text and "pin_outbound_client" not in text, rel
        assert "validate_user_destination" in text and "pin_user_client" in text, rel


# --- what a refused or failed probe says (13 Dec 2026) -------------------------
#
# On Beast a health check came back {"healthy": False, "error": ""}, and nobody could tell a refusal
# by the operator's list from a host that was down. Three things were wrong:
#   - an unlisted tailnet (100.64.0.0/10) address passed the check, because Python doesn't call that
#     range private, so the request dialled it and only the connect-time pin refused it;
#   - that refusal read "Access denied: IP address '100.96.238.120' failed custom validation",
#     naming the address a name resolves to, which the refused-destination rule forbids;
#   - a connect that timed out read "": httpx-secure raises ConnectTimeout(str(TimeoutError())).
# Every step now says which host:port and why, and never the address it resolves to.

PUBLIC = "93.184.216.34"


async def _error_of(step, url):
    try:
        out = await step(url)
    except Exception as exc:  # api_call and data_source raise
        return str(exc)
    assert out.get("healthy") is not True and out.get("success") is not True, out
    return out["error"]


def _answers(monkeypatch, check, connect):
    """The check resolves NAME to ``check``; the connect-time pin then reaches ``connect``."""
    import httpx_secure

    monkeypatch.setattr(ssrf, "_resolve", lambda host: {check})

    async def pin_resolve(self, request, hostname, port):
        return connect

    monkeypatch.setattr(httpx_secure._SSRFProtectionHook, "_resolve", pin_resolve)


STEPS = [_health_check, _api_call, _notify_webhook, _data_source]


@pytest.mark.parametrize("target", [NAME, CGNAT])
def test_an_unlisted_tailnet_address_is_refused_at_the_check(monkeypatch, target):
    monkeypatch.setattr(ssrf, "_resolve", lambda host: {CGNAT})
    with pytest.raises(ssrf.SSRFError):
        ssrf.validate_user_destination(f"https://{target}:8443/")
    monkeypatch.setenv(ENV, f"{target}:8443")
    assert ssrf.validate_user_destination(f"https://{target}:8443/")


@pytest.mark.asyncio
@pytest.mark.parametrize("step", STEPS)
async def test_a_refusal_names_the_host_and_never_its_address(wire, monkeypatch, step):
    error = await _error_of(step, URL)
    assert NAME in error and CGNAT not in error, error
    assert wire == []


@pytest.mark.asyncio
@pytest.mark.parametrize("step", STEPS)
async def test_a_refusal_at_connect_names_the_host_port_and_never_its_address(monkeypatch, step):
    _answers(monkeypatch, check=PUBLIC, connect=CGNAT)  # the name's answer changed after the check
    error = await _error_of(step, URL)
    assert f"{NAME}:8443" in error and "refused" in error and CGNAT not in error, error


@pytest.mark.asyncio
@pytest.mark.parametrize("step", STEPS)
async def test_a_connect_that_times_out_says_so(monkeypatch, step):
    import httpx_secure

    monkeypatch.setattr(ssrf, "_resolve", lambda host: {PUBLIC})

    async def never_answers(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(httpx_secure, "connect_tcp", never_answers)
    error = await _error_of(step, URL)
    assert f"{NAME}:8443" in error and "timed out" in error, error
