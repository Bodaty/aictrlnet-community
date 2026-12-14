"""core/ssrf.py: hosts a user types, the operator's private-host list, and connect-time pins.

History (4 Dec 2026, outbound-call sweep, third part): adapter credentials, webhooks and
federation peers took a host from a user. They now go through validate_user_destination /
check_user_host / check_user_destinations, pinned with pin_user_client (httpx) or
pin_aiohttp_connector (aiohttp). OUTBOUND_PRIVATE_HOSTS_ALLOWED lets an on-prem operator
list private hosts (a LAN model server or database); unset or malformed means none.
Senders that were checked but not pinned (template import, notification webhooks, the
declarative HTTP adapter) are pinned too.

Caught by our own review, no Trello card.
"""

import ipaddress
import socket

import httpx
import httpx_secure
import pytest

import core.ssrf as ssrf

ENV = "OUTBOUND_PRIVATE_HOSTS_ALLOWED"


@pytest.fixture(autouse=True)
def no_listing(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _ip(value):
    return ipaddress.ip_address(value)


def test_with_no_list_every_private_user_host_is_refused():
    for url in ("http://10.0.0.5/x", "http://127.0.0.1:11434", "http://localhost:5432", "http://[fd00::5]/"):
        with pytest.raises(ssrf.SSRFError):
            ssrf.validate_user_destination(url)
    assert ssrf.validate_user_destination("https://outbound-check.invalid/x")


def test_a_listed_host_and_port_is_allowed_and_nothing_else(monkeypatch):
    monkeypatch.setenv(ENV, "10.0.0.9:11434, 10.0.0.10, [fd00::5]:8000")
    assert ssrf.validate_user_destination("http://10.0.0.9:11434/api")
    assert ssrf.validate_user_destination("http://10.0.0.10:9999/api")
    assert ssrf.validate_user_destination("http://[fd00::5]:8000/v1")
    for url in ("http://10.0.0.9:22/", "http://10.0.0.8:11434/", "http://[fd00::5]:8001/"):
        with pytest.raises(ssrf.SSRFError):
            ssrf.validate_user_destination(url)
    with pytest.raises(ssrf.SSRFError):  # the strict check is unchanged by the list
        ssrf.validate_outbound_url("http://10.0.0.9:11434/api")


def test_metadata_and_link_local_are_never_allowed_even_when_listed(monkeypatch):
    monkeypatch.setenv(ENV, "169.254.169.254, metadata.google.internal")
    for url in ("http://169.254.169.254/latest", "http://metadata.google.internal/"):
        with pytest.raises(ssrf.SSRFError):
            ssrf.validate_user_destination(url)
    assert ssrf._pin_validator_listed("x.lan", _ip("169.254.169.254"), 80) is False


@pytest.mark.parametrize("raw", ["bad host", "10.0.0.9:port", "[fd00::5", "a/b", "10.0.0.9:70000"])
def test_a_malformed_list_allows_nothing(raw, monkeypatch):
    monkeypatch.setenv(ENV, f"10.0.0.9, {raw}")
    assert ssrf.private_hosts_allowed() == frozenset()
    with pytest.raises(ssrf.SSRFError):
        ssrf.validate_user_destination("http://10.0.0.9/")


def test_the_pin_checks_the_address_actually_dialled(monkeypatch):
    monkeypatch.setenv(ENV, "model.lan:11434")
    assert ssrf._pin_validator_listed("model.lan", _ip("192.168.1.5"), 11434) is True
    assert ssrf._pin_validator_listed("model.lan", _ip("192.168.1.5"), 22) is False
    assert ssrf._pin_validator_listed("public.invalid", _ip("192.168.1.5"), 443) is False  # a rebind
    assert ssrf._pin_validator_listed("public.invalid", _ip("::ffff:10.0.0.8"), 443) is False
    assert ssrf._pin_validator_listed("public.invalid", _ip("8.8.8.8"), 443) is True


def test_a_user_pinned_client_carries_the_connect_time_check():
    client = ssrf.pin_user_client(httpx.AsyncClient())
    assert any(isinstance(h, httpx_secure._SSRFProtectionHook) for h in client.event_hooks["request"])


def test_a_bare_host_resolves_to_the_address_that_is_dialled(monkeypatch):
    monkeypatch.setenv(ENV, "db.lan:5432")
    monkeypatch.setattr(ssrf, "_resolve", lambda host: {"10.0.0.9"} if host == "db.lan" else set())
    assert ssrf.check_user_host("db.lan", 5432) == "10.0.0.9"
    for host, port in (("db.lan", 3306), ("127.0.0.1", 5432), ("localhost", 6379), ("nowhere.invalid", 5432)):
        with pytest.raises(ssrf.SSRFError):
            ssrf.check_user_host(host, port)


@pytest.mark.parametrize("source", [
    {"base_url": "http://10.0.0.5:11434"},
    {"instance_url": "http://169.254.169.254"},
    {"endpoint": "127.0.0.1"},
    {"url": "postgresql://10.1.1.1:5432/db"},
    {"host": "localhost", "port": 6379},
    {"smtp_host": "10.0.0.5", "smtp_port": 25},
    {"webhook_url": "http://[::1]/hook"},
])
def test_every_destination_key_in_credentials_or_settings_is_checked(source):
    with pytest.raises(ssrf.SSRFError):
        ssrf.check_user_destinations({"api_key": "k"}, source)


def test_credentials_without_a_destination_or_with_a_path_pass():
    ssrf.check_user_destinations({"api_key": "k", "endpoint": "/v1/chat"},
                                 {"base_url": "https://outbound-check.invalid"}, None)


@pytest.mark.asyncio
async def test_the_aiohttp_connector_refuses_a_name_that_resolves_privately(monkeypatch):
    import aiohttp

    async def resolve(self, host, port=0, family=socket.AF_INET):
        address = "10.0.0.5" if host == "rebound.invalid" else "93.184.216.34"
        return [{"hostname": host, "host": address, "port": port, "family": family, "proto": 0, "flags": 0}]

    monkeypatch.setattr(aiohttp.ThreadedResolver, "resolve", resolve)
    connector = ssrf.pin_aiohttp_connector()
    try:
        with pytest.raises(OSError):
            await connector._resolver.resolve("rebound.invalid", 80)
        with pytest.raises(OSError):
            await connector._resolver.resolve("localhost", 80)
        assert (await connector._resolver.resolve("public.invalid", 443))[0]["host"] == "93.184.216.34"
    finally:
        await connector.close()


@pytest.mark.asyncio
async def test_checked_senders_are_pinned_too(monkeypatch):
    """Template import, notification webhooks and the declarative HTTP adapter were checked
    when called but connected wherever DNS then answered."""
    pinned = []

    def spying(real):
        def spy(client):
            pinned.append(client)
            return real(client)
        return spy

    # Notification webhooks pin with pin_user_client since G186 (12 Dec 2026): a recipient URL is a
    # host a user typed, so a private host:port the operator listed is reachable.
    monkeypatch.setattr(ssrf, "pin_outbound_client", spying(ssrf.pin_outbound_client))
    monkeypatch.setattr(ssrf, "pin_user_client", spying(ssrf.pin_user_client))

    async def refuse(self, request, *args, **kwargs):
        raise httpx.ConnectError("no requests in this test")

    monkeypatch.setattr(httpx.AsyncClient, "send", refuse)

    from services.workflow_template_service import WorkflowTemplateService

    with pytest.raises(Exception):
        await WorkflowTemplateService().import_template("https://outbound-check.invalid/t.json", "json", "u1")
    assert len(pinned) == 1

    from nodes.implementations.notification_node import NotificationNode
    from nodes.models import NodeConfig, NodeType

    node = NotificationNode(NodeConfig(id="n1", name="n", type=NodeType.TASK,
                                       parameters={"channel": "webhook"}))
    await node._send_webhook([{"address": "https://outbound-check.invalid/hook"}], {"subject": "s", "body": "b"})
    assert len(pinned) == 2


@pytest.mark.asyncio
async def test_the_declarative_http_adapter_client_is_pinned():
    from adapters.implementations.utility.declarative_http_adapter import DeclarativeHTTPAdapter
    from adapters.models import AdapterCategory, AdapterConfig

    adapter = DeclarativeHTTPAdapter(AdapterConfig(
        name="d", category=AdapterCategory.INTEGRATION,
        custom_config={"declarative_spec": {"base_url": "https://outbound-check.invalid", "capabilities": []}}))
    await adapter.initialize()
    try:
        assert any(isinstance(h, httpx_secure._SSRFProtectionHook) for h in adapter.client.event_hooks["request"])
    finally:
        await adapter.shutdown()
