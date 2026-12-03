"""Channel replies reach their adapter with the deployment's credentials, or say what is missing.

`send_text` built every channel adapter as `adapter_class({})`: no AdapterConfig and no
credentials, and never initialised the adapter, so each Telegram, WhatsApp, SMS, Slack and
Discord reply failed and came back "not delivered". The credentials come from deployment
settings, one platform bot per channel, as email's do; a channel without them answers
"<channel> not configured". A caller holding a channel binding with its own Slack bot token
passes it, and it is used instead.
"""
import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterResponse
from adapters.registry import adapter_registry

CHANNEL_SETTINGS = {
    "telegram": ({"TELEGRAM_BOT_TOKEN": "tg-token"}, {"bot_token": "tg-token"}),
    "whatsapp": ({"WHATSAPP_ACCESS_TOKEN": "wa-token", "WHATSAPP_PHONE_NUMBER_ID": "1555"},
                 {"access_token": "wa-token", "phone_number_id": "1555"}),
    "twilio": ({"TWILIO_ACCOUNT_SID": "AC1", "TWILIO_AUTH_TOKEN": "tw-auth", "TWILIO_FROM_NUMBER": "+15550001111"},
               {"account_sid": "AC1", "auth_token": "tw-auth", "from_number": "+15550001111"}),
    "slack": ({"SLACK_BOT_TOKEN": "xoxb-platform"}, {"bot_token": "xoxb-platform"}),
    "discord": ({"DISCORD_BOT_TOKEN": "dc-token"}, {"bot_token": "dc-token"}),
}
ALL_VARS = {var for env, _ in CHANNEL_SETTINGS.values() for var in env}


@pytest.fixture
def adapters(monkeypatch):
    """Every channel adapter replaced by one that records how it was built and used."""
    built = []

    class _Recording(BaseAdapter):
        """A real BaseAdapter, so the send runs its lifecycle: start, handle_request, stop."""

        def __init__(self, config):
            super().__init__(config)
            self.calls = []
            built.append(self)

        async def initialize(self):
            self.calls.append("initialize")

        def get_capabilities(self):
            return [AdapterCapability(name=n, description=n)
                    for n in ("send_message", "send_sms", "send_email")]

        async def execute(self, request):
            self.calls.append(("execute", request.capability))
            return AdapterResponse(request_id=request.id, capability=request.capability,
                                   status="success", duration_ms=0.0)

        async def shutdown(self):
            self.calls.append("shutdown")

    monkeypatch.setattr(adapter_registry, "get_adapter_class", lambda name: _Recording)
    for var in ALL_VARS:
        monkeypatch.delenv(var, raising=False)
    return built


@pytest.mark.parametrize("channel", sorted(CHANNEL_SETTINGS))
@pytest.mark.asyncio
async def test_a_configured_channel_sends_with_its_credentials(channel, adapters, monkeypatch):
    from services.channel_outbound import send_text

    env, credentials = CHANNEL_SETTINGS[channel]
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    delivery = await send_text(channel, "recipient-1", "hello")

    assert delivery.delivered, delivery.reason
    [adapter] = adapters
    assert {k: adapter.config.credentials.get(k) for k in credentials} == credentials
    assert adapter.calls[0] == "initialize" and adapter.calls[-1] == "shutdown"


@pytest.mark.parametrize("channel", sorted(CHANNEL_SETTINGS))
@pytest.mark.asyncio
async def test_an_unconfigured_channel_says_so_and_builds_nothing(channel, adapters):
    from services.channel_outbound import send_text

    delivery = await send_text(channel, "recipient-1", "hello")
    assert not delivery.delivered and delivery.reason == f"{channel} not configured"
    assert adapters == []


@pytest.mark.asyncio
async def test_a_bindings_own_slack_bot_token_is_used_over_the_platforms(adapters, monkeypatch):
    from services.channel_outbound import send_text

    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-platform")
    delivery = await send_text("slack", "C1", "hello", credentials={"bot_token": "xoxb-binding"})
    assert delivery.delivered
    assert adapters[0].config.credentials["bot_token"] == "xoxb-binding"


@pytest.mark.asyncio
async def test_a_phi_refusal_still_comes_first(adapters, monkeypatch):
    from core import phi_outbound
    from services.channel_outbound import send_text

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tg-token")
    monkeypatch.setattr(phi_outbound, "refusal_for", lambda channel, text: "PHI mode: not on this channel")
    delivery = await send_text("telegram", "recipient-1", "hello")
    assert not delivery.delivered and delivery.reason == "PHI mode: not on this channel"
    assert adapters == []


def test_the_inbound_signing_secrets_are_read_from_the_environment(monkeypatch):
    """The webhook read them with getattr on Settings, which ignored undeclared variables, so in a
    deploy environment Telegram, WhatsApp, Twilio and Slack webhooks were refused even when set."""
    from core.config import get_settings

    secrets = {"SLACK_SIGNING_SECRET": "s1", "WHATSAPP_APP_SECRET": "s2", "TELEGRAM_SECRET_TOKEN": "s3",
               "TWILIO_AUTH_TOKEN": "s4"}
    for var, value in secrets.items():
        monkeypatch.setenv(var, value)
    settings = get_settings()
    assert {var: getattr(settings, var, "") for var in secrets} == secrets
