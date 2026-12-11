"""track_clicks / track_opens over SMTP: SendGrid's relay ignores the API's tracking_settings, so the
choice goes as its X-SMTPAPI header (clicktrack and opentrack filters). Without it, a message sent
through smtp.sendgrid.net with track_clicks=False still had its links rewritten to click-tracking
redirects whenever the SendGrid account had click tracking on.
"""
import email
import email.utils
import json

import pytest

from adapters.implementations.communication import email_adapter as mod
from adapters.implementations.communication.email_adapter import EmailAdapter
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest


@pytest.fixture(autouse=True)
def _smtp_host_resolves(monkeypatch):
    """The SMTP host resolves to a public address without DNS (unit tests run with outside DNS blocked,
    tests/smoke_common/unit_dns_guard.py). Only resolution and the dial are stubbed: the user-host check still runs."""
    from core import ssrf

    monkeypatch.setattr(ssrf, "_resolve", lambda host: {"93.184.216.34"})

    # The adapter dials the checked address itself (core.ssrf.open_pinned_socket); hand it one end of
    # a local socket pair instead, so nothing connects. FakeSMTP takes the socket and never uses it.
    import socket
    ends = socket.socketpair()

    async def pinned(address, port, timeout=None):
        assert address == "93.184.216.34"
        return ends[0]

    monkeypatch.setattr(ssrf, "open_pinned_socket", pinned)
    yield
    for end in ends:
        end.close()


def _smtp_adapter():
    return EmailAdapter(AdapterConfig(name="email", category=AdapterCategory.COMMUNICATION,
                                      credentials={"smtp_host": "smtp.sendgrid.net", "smtp_username": "apikey",
                                                   "smtp_password": "p", "from_email": "noreply@example.com"}))


def _capture(monkeypatch):
    sent = {}

    class FakeSMTP:
        def __init__(self, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def login(self, *a):
            pass

        async def send_message(self, msg, recipients=None):
            sent["msg"] = email.message_from_bytes(msg.as_bytes())

    monkeypatch.setattr(mod.aiosmtplib, "SMTP", FakeSMTP)
    return sent


async def _send(monkeypatch, **extra):
    sent = _capture(monkeypatch)
    r = await _smtp_adapter().execute(AdapterRequest(
        capability="send_email",
        parameters={"to": "person@example.org", "subject": "Your report",
                    "body": "Order: https://example.com/order?utm_source=report", **extra}))
    assert r.status == "success", r.error
    return sent["msg"]


@pytest.mark.asyncio
async def test_tracking_off_goes_as_the_x_smtpapi_header(monkeypatch):
    msg = await _send(monkeypatch, track_clicks=False, track_opens=False)
    assert json.loads(msg["X-SMTPAPI"]) == {"filters": {
        "clicktrack": {"settings": {"enable": 0, "enable_text": False}},
        "opentrack": {"settings": {"enable": 0}}}}


@pytest.mark.asyncio
async def test_tracking_on_is_passed_through_too(monkeypatch):
    msg = await _send(monkeypatch, track_clicks=True)
    assert json.loads(msg["X-SMTPAPI"]) == {"filters": {"clicktrack": {"settings": {"enable": 1, "enable_text": True}}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"track_clicks": "false"}, {"track_clicks": 0}, {"track_opens": None}])
async def test_no_header_unless_a_flag_is_a_real_bool(monkeypatch, extra):
    msg = await _send(monkeypatch, **extra)
    assert msg["X-SMTPAPI"] is None


@pytest.mark.asyncio
async def test_sender_name_and_reply_to_go_on_the_message(monkeypatch):
    msg = await _send(monkeypatch, from_email="support@example.com", from_name="Example Support",
                      reply_to="support@example.com")
    assert email.utils.parseaddr(msg["From"]) == ("Example Support", "support@example.com")
    assert msg["Reply-To"] == "support@example.com"


# -- list_unsubscribe: RFC 2369 / RFC 8058 one-click headers ------------------------------------------------------

UNSUB = "https://leads.example.test/unsubscribe?t=instant-1.abc"


@pytest.mark.asyncio
async def test_list_unsubscribe_adds_both_headers_over_smtp(monkeypatch):
    msg = await _send(monkeypatch, list_unsubscribe=UNSUB)
    assert msg["List-Unsubscribe"] == f"<{UNSUB}>"
    assert msg["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click"


@pytest.mark.asyncio
async def test_no_unsubscribe_headers_unless_asked(monkeypatch):
    msg = await _send(monkeypatch)
    assert msg["List-Unsubscribe"] is None and msg["List-Unsubscribe-Post"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["http://leads.example.test/u", "mailto:x@example.com", "https://a/b>\r\nBcc: x@y",
                                 "https://a/<b>", 5])
async def test_a_bad_unsubscribe_link_refuses_the_send(monkeypatch, bad):
    sent = _capture(monkeypatch)
    r = await _smtp_adapter().execute(AdapterRequest(
        capability="send_email", parameters={"to": "person@example.org", "subject": "s", "body": "b",
                                             "list_unsubscribe": bad}))
    assert r.status == "error" and "msg" not in sent
