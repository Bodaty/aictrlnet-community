"""Outbound email from Community: SendGrid provider and channel_outbound config (G94)."""
import json
from types import SimpleNamespace

import httpx
import pytest

from adapters.implementations.communication.email_adapter import EmailAdapter
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest, AdapterResponse
from services import channel_outbound


def _sendgrid_config():
    return AdapterConfig(
        name="email",
        category=AdapterCategory.COMMUNICATION,
        credentials={"provider": "sendgrid", "api_key": "SG.test-key", "from_email": "swarm@example.com"},
    )


def _patch_httpx(monkeypatch, handler):
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


@pytest.mark.asyncio
async def test_sendgrid_provider_posts_mail_send(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(202)

    _patch_httpx(monkeypatch, handler)
    adapter = EmailAdapter(_sendgrid_config())
    response = await adapter.execute(
        AdapterRequest(
            capability="send_email",
            parameters={"to": "person@example.org", "subject": "Re: odd text", "body": "No scam signs found"},
        )
    )
    assert response.status == "success", response.error
    assert seen["url"] == "https://api.sendgrid.com/v3/mail/send"
    assert seen["auth"] == "Bearer SG.test-key"
    body = seen["body"]
    assert body["personalizations"][0]["to"] == [{"email": "person@example.org"}]
    assert body["from"]["email"] == "swarm@example.com"
    assert body["subject"] == "Re: odd text"
    assert body["content"] == [{"type": "text/plain", "value": "No scam signs found"}]


@pytest.mark.asyncio
async def test_sendgrid_non_2xx_is_a_failed_response(monkeypatch):
    _patch_httpx(monkeypatch, lambda r: httpx.Response(401, text="unauthorized"))
    adapter = EmailAdapter(_sendgrid_config())
    response = await adapter.execute(
        AdapterRequest(capability="send_email", parameters={"to": "a@b.co", "subject": "s", "body": "b"})
    )
    assert response.status == "error"
    assert "401" in response.error


def _settings(**over):
    base = dict(
        SENDGRID_API_KEY="", EMAIL_FROM_ADDRESS="swarm@example.com",
        SMTP_HOST="smtp.example.com", SMTP_PORT=587, SMTP_USERNAME="", SMTP_PASSWORD="", SMTP_USE_TLS=True,
        AICTRLNET_PHI_MODE=False, AICTRLNET_PHI_OUTBOUND_CHANNELS="",
    )
    base.update(over)
    return SimpleNamespace(**base)


@pytest.mark.asyncio
async def test_channel_outbound_email_no_longer_sends_empty_config(monkeypatch):
    captured = {}

    class Recorder(EmailAdapter):
        async def execute(self, request):
            captured["config"] = self.config
            return AdapterResponse(request_id=request.id, capability=request.capability,
                                   status="success", duration_ms=0.0)

    monkeypatch.setattr(channel_outbound.adapter_registry, "get_adapter_class", lambda n: Recorder)
    monkeypatch.setattr("core.config.get_settings", lambda: _settings(SENDGRID_API_KEY="SG.abc"))
    result = await channel_outbound.send_text("email", "p@example.org", "hello")
    assert result.delivered
    creds = captured["config"].credentials
    assert creds == {"provider": "sendgrid", "api_key": "SG.abc", "from_email": "swarm@example.com"}


@pytest.mark.asyncio
async def test_channel_outbound_email_falls_back_to_smtp(monkeypatch):
    captured = {}

    class Recorder(EmailAdapter):
        async def execute(self, request):
            captured["config"] = self.config
            return AdapterResponse(request_id=request.id, capability=request.capability,
                                   status="success", duration_ms=0.0)

    monkeypatch.setattr(channel_outbound.adapter_registry, "get_adapter_class", lambda n: Recorder)
    monkeypatch.setattr(
        "core.config.get_settings",
        lambda: _settings(SMTP_USERNAME="u", SMTP_PASSWORD="p"),
    )
    result = await channel_outbound.send_text("email", "p@example.org", "hello")
    assert result.delivered
    creds = captured["config"].credentials
    assert creds["smtp_username"] == "u" and creds["smtp_password"] == "p"
    assert creds["smtp_host"] == "smtp.example.com" and creds["from_email"] == "swarm@example.com"


@pytest.mark.asyncio
async def test_channel_outbound_email_unconfigured_does_not_attempt(monkeypatch):
    def boom(name):
        raise AssertionError("adapter must not be built when email is unconfigured")

    monkeypatch.setattr(channel_outbound.adapter_registry, "get_adapter_class", boom)
    monkeypatch.setattr("core.config.get_settings", lambda: _settings())
    result = await channel_outbound.send_text("email", "p@example.org", "hello")
    assert not result.delivered
    assert result.reason == "email not configured"


@pytest.mark.parametrize("params,expected", [
    ({}, None),
    ({"track_clicks": False}, {"click_tracking": {"enable": False, "enable_text": False}}),
    ({"track_clicks": False, "track_opens": False},
     {"click_tracking": {"enable": False, "enable_text": False}, "open_tracking": {"enable": False}}),
    ({"track_clicks": "false"}, None),  # only a real bool changes the account's setting
])
@pytest.mark.asyncio
async def test_sendgrid_tracking_is_set_per_message_only_when_asked(monkeypatch, params, expected):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(202)

    _patch_httpx(monkeypatch, handler)
    response = await EmailAdapter(_sendgrid_config()).execute(AdapterRequest(
        capability="send_email",
        parameters={"to": "person@example.org", "subject": "s", "body": "b", **params}))
    assert response.status == "success", response.error
    assert seen["body"].get("tracking_settings") == expected


@pytest.mark.asyncio
async def test_sendgrid_carries_the_one_click_unsubscribe_headers(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(202)

    _patch_httpx(monkeypatch, handler)
    url = "https://leads.example.test/unsubscribe?t=instant-1.abc"
    r = await EmailAdapter(_sendgrid_config()).execute(AdapterRequest(
        capability="send_email", parameters={"to": "person@example.org", "subject": "s", "body": "b",
                                             "list_unsubscribe": url}))
    assert r.status == "success", r.error
    assert seen["body"]["headers"] == {"List-Unsubscribe": f"<{url}>",
                                       "List-Unsubscribe-Post": "List-Unsubscribe=One-Click"}
