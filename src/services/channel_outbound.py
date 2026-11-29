"""Deliver a text message to a channel identity through its channel adapter.

Used by the channel webhook (the assistant's reply) and by the MCP
`send_channel_message` tool (a message to the caller's own linked account).
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest
from adapters.registry import adapter_registry

logger = logging.getLogger(__name__)

CHANNEL_TYPES = ("telegram", "whatsapp", "twilio", "slack", "discord", "email")


@dataclass
class Delivery:
    delivered: bool
    reason: Optional[str] = None


def _email_config() -> Optional[AdapterConfig]:
    from core.config import get_settings

    settings = get_settings()
    from_email = settings.EMAIL_FROM_ADDRESS
    if settings.SENDGRID_API_KEY:
        credentials = {
            "provider": "sendgrid",
            "api_key": settings.SENDGRID_API_KEY,
            "from_email": from_email,
        }
    elif settings.SMTP_USERNAME and settings.SMTP_PASSWORD:
        credentials = {
            "smtp_host": settings.SMTP_HOST,
            "smtp_port": settings.SMTP_PORT,
            "smtp_username": settings.SMTP_USERNAME,
            "smtp_password": settings.SMTP_PASSWORD,
            "smtp_use_tls": settings.SMTP_USE_TLS,
            "from_email": from_email,
        }
    else:
        return None
    return AdapterConfig(name="email", category=AdapterCategory.COMMUNICATION, credentials=credentials)


def _request(channel_type: str, recipient_id: str, text: str, meta: Dict[str, Any]):
    if channel_type == "telegram":
        return "telegram", "send_message", {"chat_id": meta.get("chat_id", recipient_id), "text": text}
    if channel_type == "whatsapp":
        return "whatsapp", "send_message", {"to": recipient_id, "text": text}
    if channel_type == "twilio":
        return "twilio", "send_sms", {"to": recipient_id, "body": text}
    if channel_type == "slack":
        return "slack", "send_message", {"channel": meta.get("channel", recipient_id), "text": text}
    if channel_type == "discord":
        return "discord", "send_message", {"channel_id": meta.get("channel_id", recipient_id), "content": text}
    if channel_type == "email":
        subject = meta.get("subject")
        return "email", "send_email", {
            "to": recipient_id,
            "subject": f"Re: {subject}" if subject else "AICtrlNet",
            "body": text,
        }
    return None


async def send_text(
    channel_type: str,
    recipient_id: str,
    text: Any,
    platform_metadata: Optional[Dict[str, Any]] = None,
) -> Delivery:
    """Send `text` to `recipient_id` on `channel_type`. Never raises.

    Under PHI mode only a ``DeidentifiedNudge`` on an allowlisted channel goes
    (core/phi_outbound.py); anything else is refused here."""
    from core.phi_outbound import DeidentifiedNudge, refusal_for

    refused = refusal_for(channel_type, text)
    if refused:
        return Delivery(False, refused)
    if isinstance(text, DeidentifiedNudge):
        text = text.render()
    if not text:
        return Delivery(False, "empty message")
    entry = _request(channel_type, recipient_id, text, platform_metadata or {})
    if entry is None:
        return Delivery(False, f"unsupported channel '{channel_type}'")
    adapter_name, capability, params = entry
    adapter_config: Any = {}
    if adapter_name == "email":
        adapter_config = _email_config()
        if adapter_config is None:
            return Delivery(False, "email not configured")
    adapter_class = adapter_registry.get_adapter_class(adapter_name)
    if not adapter_class:
        return Delivery(False, f"the {adapter_name} adapter is not registered")
    try:
        response = await adapter_class(adapter_config).execute(
            AdapterRequest(capability=capability, parameters=params)
        )
    except Exception as e:
        logger.warning(f"Failed to send via {channel_type}: {e}")
        return Delivery(False, f"{channel_type} send failed: {type(e).__name__}")
    if getattr(response, "status", "success") == "error":
        return Delivery(False, response.error or f"{channel_type} send failed")
    return Delivery(True)
