"""A webhook's signing secret and custom header values are stored encrypted.

Both sat in clear in ``webhooks``: ``secret`` (the HMAC signing key) and
``custom_headers`` (where callers put ``Authorization`` values), while
``auth_value_encrypted`` was never written. Now the headers are encrypted into
``auth_value_encrypted`` and the secret is encrypted in place, both through
core.crypto (AES-256-GCM). Delivery decrypts them, and rows written before still
deliver until the rotation script moves them (PQ-2,
.claude/plans/post-quantum-readiness-plan.md).
"""
import hashlib
import hmac
import json
from unittest.mock import AsyncMock, MagicMock

from core.crypto import decrypt_data
from models.webhook import Webhook
from schemas.webhook import WebhookCreate, WebhookUpdate
from services.webhook_service import WebhookService

SECRET = "whsec-signing-key-do-not-store-clear"
HEADERS = {"Authorization": "Bearer hdr-token-do-not-store-clear", "X-Tenant": "acme"}
PAYLOAD = {"event": "task.created", "data": {"id": 1}}


def _service():
    db = MagicMock()
    db.add = MagicMock()
    db.commit = AsyncMock()

    async def _refresh(obj):
        from datetime import datetime

        obj.id = obj.id or "wh-1"
        obj.created_at = obj.created_at or datetime.utcnow()
        obj.updated_at = obj.updated_at or datetime.utcnow()
        for name, default in (("is_active", True), ("consecutive_failures", 0),
                              ("total_deliveries", 0), ("total_failures", 0)):
            if getattr(obj, name) is None:
                setattr(obj, name, default)

    db.refresh = AsyncMock(side_effect=_refresh)
    return WebhookService(db), db


def _signature(secret, payload):
    body = json.dumps(payload, sort_keys=True).encode()
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


async def _created():
    service, db = _service()
    response = await service.create_webhook("u-1", WebhookCreate(
        name="hook", url="https://example.test/hook", events=["task.created"],
        secret=SECRET, custom_headers=HEADERS))
    webhook = db.add.call_args.args[0]
    return service, webhook, response


async def test_the_stored_row_holds_neither_value_in_clear():
    _, webhook, _ = await _created()
    stored = json.dumps({c.name: str(getattr(webhook, c.key, None)) for c in Webhook.__table__.columns})
    assert SECRET not in stored
    assert "hdr-token-do-not-store-clear" not in stored
    assert decrypt_data(webhook.auth_value_encrypted) == HEADERS
    assert decrypt_data(webhook.secret) == SECRET


async def test_create_still_shows_the_secret_once():
    _, _, response = await _created()
    assert response.secret == SECRET


async def test_delivery_sends_the_headers_and_signs_with_the_secret():
    service, webhook, _ = await _created()
    webhook.total_deliveries = 0
    headers = service._prepare_headers(webhook, PAYLOAD)
    assert headers["Authorization"] == HEADERS["Authorization"]
    assert headers["X-Tenant"] == "acme"
    sent = headers["X-Webhook-Signature"]
    assert _signature(SECRET, PAYLOAD) in sent


async def test_a_row_written_before_still_delivers():
    service, _ = _service()
    legacy = Webhook(id="wh-old", user_id="u-1", name="old", url="https://example.test/old",
                     secret=SECRET, custom_headers=HEADERS, total_deliveries=0)
    headers = service._prepare_headers(legacy, PAYLOAD)
    assert headers["Authorization"] == HEADERS["Authorization"]
    assert _signature(SECRET, PAYLOAD) in headers["X-Webhook-Signature"]


async def test_updating_the_headers_keeps_them_encrypted():
    service, webhook, _ = await _created()
    from sqlalchemy.engine import Result

    result = MagicMock(spec=Result)
    result.scalar_one_or_none.return_value = webhook
    service.db.execute = AsyncMock(return_value=result)
    await service.update_webhook("u-1", webhook.id, WebhookUpdate(
        custom_headers={"Authorization": "Bearer rotated-do-not-store-clear"}))
    assert "rotated-do-not-store-clear" not in json.dumps(webhook.custom_headers or {})
    assert decrypt_data(webhook.auth_value_encrypted) == {"Authorization": "Bearer rotated-do-not-store-clear"}

