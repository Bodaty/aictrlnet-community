"""Service for managing webhooks with secure delivery and retry logic."""

import hmac
import hashlib
import json
import asyncio
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, desc
import httpx
import logging

from core.crypto import decrypt_data, encrypt_data
from core.ssrf import pin_outbound_client, validate_outbound_url

from models import Webhook, WebhookDelivery, User
from schemas import (
    WebhookCreate, WebhookResponse, WebhookCreateResponse,
    WebhookUpdate, WebhookListResponse, WebhookTestRequest,
    WebhookTestResponse, WebhookDeliveryListResponse,
    WebhookDeliveryResponse
)
from core.error_refs import log_failure

logger = logging.getLogger(__name__)


class WebhookService:
    """Service for managing webhooks."""
    
    def __init__(self, db: AsyncSession):
        self.db = db
        self.http_client = pin_outbound_client(httpx.AsyncClient(timeout=30.0, follow_redirects=False))
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.http_client.aclose()
    
    async def create_webhook(
        self,
        user_id: str,
        data: WebhookCreate
    ) -> WebhookCreateResponse:
        """Create a new webhook for a user."""
        # Create the webhook record
        webhook = Webhook(
            user_id=user_id,
            name=data.name,
            description=data.description,
            url=str(data.url),
            events=data.events,
            # Both are secrets, so neither is stored in clear (PQ-2): the signing
            # secret is encrypted in place, the header values go to
            # auth_value_encrypted, and custom_headers keeps nothing.
            secret=encrypt_data(data.secret) if data.secret else None,
            custom_headers={},
            auth_value_encrypted=encrypt_data(data.custom_headers) if data.custom_headers else None,
            max_retries=data.max_retries,
            retry_delay_seconds=data.retry_delay_seconds,
            timeout_seconds=data.timeout_seconds
        )
        
        self.db.add(webhook)
        await self.db.commit()
        await self.db.refresh(webhook)
        
        # Return response with secret (only time it's shown)
        response_data = webhook.to_dict()
        response_data['secret'] = data.secret
        
        return WebhookCreateResponse(**response_data)
    
    async def list_user_webhooks(
        self,
        user_id: str,
        is_active: Optional[bool] = None,
        event_type: Optional[str] = None
    ) -> WebhookListResponse:
        """List all webhooks for a user."""
        query = select(Webhook).where(Webhook.user_id == user_id)
        
        if is_active is not None:
            query = query.where(Webhook.is_active == is_active)
        
        # Filter by event type (supports wildcards)
        if event_type:
            # Use PostgreSQL's array operators
            query = query.where(
                Webhook.events.contains([event_type])
            )
        
        query = query.order_by(Webhook.created_at.desc())
        
        result = await self.db.execute(query)
        webhooks = result.scalars().all()
        
        return WebhookListResponse(
            webhooks=[WebhookResponse(**webhook.to_dict()) for webhook in webhooks],
            total=len(webhooks)
        )
    
    async def get_webhook(
        self,
        user_id: str,
        webhook_id: str
    ) -> Optional[WebhookResponse]:
        """Get a specific webhook."""
        result = await self.db.execute(
            select(Webhook).where(
                and_(
                    Webhook.id == webhook_id,
                    Webhook.user_id == user_id
                )
            )
        )
        webhook = result.scalar_one_or_none()
        
        if webhook:
            return WebhookResponse(**webhook.to_dict())
        return None
    
    async def update_webhook(
        self,
        user_id: str,
        webhook_id: str,
        data: WebhookUpdate
    ) -> Optional[WebhookResponse]:
        """Update a webhook."""
        result = await self.db.execute(
            select(Webhook).where(
                and_(
                    Webhook.id == webhook_id,
                    Webhook.user_id == user_id
                )
            )
        )
        webhook = result.scalar_one_or_none()
        
        if not webhook:
            return None
        
        # Update fields
        update_data = data.dict(exclude_unset=True)
        for field, value in update_data.items():
            if field == 'url' and value:
                # Resetting URL clears failure statistics
                webhook.consecutive_failures = 0
                webhook.last_failure_at = None
                value = str(value)  # Convert HttpUrl to string
            if field == 'custom_headers':
                webhook.custom_headers = {}
                webhook.auth_value_encrypted = encrypt_data(value) if value else None
                continue
            setattr(webhook, field, value)
        
        webhook.updated_at = datetime.utcnow()
        
        await self.db.commit()
        await self.db.refresh(webhook)
        
        return WebhookResponse(**webhook.to_dict())
    
    async def delete_webhook(
        self,
        user_id: str,
        webhook_id: str
    ) -> bool:
        """Delete a webhook."""
        result = await self.db.execute(
            select(Webhook).where(
                and_(
                    Webhook.id == webhook_id,
                    Webhook.user_id == user_id
                )
            )
        )
        webhook = result.scalar_one_or_none()
        
        if not webhook:
            return False
        
        await self.db.delete(webhook)
        await self.db.commit()
        return True
    
    async def enable_webhook(
        self,
        user_id: str,
        webhook_id: str
    ) -> Optional[WebhookResponse]:
        """Enable a webhook."""
        result = await self.db.execute(
            select(Webhook).where(
                and_(
                    Webhook.id == webhook_id,
                    Webhook.user_id == user_id
                )
            )
        )
        webhook = result.scalar_one_or_none()
        
        if not webhook:
            return None
        
        webhook.is_active = True
        webhook.consecutive_failures = 0  # Reset failure count
        webhook.updated_at = datetime.utcnow()
        
        await self.db.commit()
        await self.db.refresh(webhook)
        
        return WebhookResponse(**webhook.to_dict())
    
    async def disable_webhook(
        self,
        user_id: str,
        webhook_id: str,
        reason: Optional[str] = None
    ) -> Optional[WebhookResponse]:
        """Disable a webhook."""
        result = await self.db.execute(
            select(Webhook).where(
                and_(
                    Webhook.id == webhook_id,
                    Webhook.user_id == user_id
                )
            )
        )
        webhook = result.scalar_one_or_none()
        
        if not webhook:
            return None
        
        webhook.is_active = False
        webhook.updated_at = datetime.utcnow()
        
        # Log the reason if provided
        if reason:
            logger.info(f"Webhook {webhook_id} disabled: {reason}")
        
        await self.db.commit()
        await self.db.refresh(webhook)
        
        return WebhookResponse(**webhook.to_dict())
    
    async def test_webhook(
        self,
        webhook_id: str,
        data: WebhookTestRequest
    ) -> WebhookTestResponse:
        """Test a webhook by sending a test payload."""
        result = await self.db.execute(
            select(Webhook).where(Webhook.id == webhook_id)
        )
        webhook = result.scalar_one_or_none()
        
        if not webhook:
            return WebhookTestResponse(
                success=False,
                error_message="Webhook not found"
            )
        
        # Prepare test payload
        payload = {
            "event": data.event_type,
            "data": data.payload,
            "timestamp": datetime.utcnow().isoformat(),
            "test": True
        }
        
        # Send test request
        start_time = datetime.utcnow()
        try:
            headers = self._prepare_headers(webhook, payload)

            # SSRF guard at send time (re-resolves DNS to defeat rebinding).
            validate_outbound_url(webhook.url)
            response = await self.http_client.post(
                webhook.url,
                content=json.dumps(payload, sort_keys=True).encode("utf-8"),
                headers=headers,
                timeout=webhook.timeout_seconds
            )
            
            response_time_ms = int((datetime.utcnow() - start_time).total_seconds() * 1000)
            
            return WebhookTestResponse(
                success=response.status_code < 300,
                status_code=response.status_code,
                response_time_ms=response_time_ms,
                response_body=response.text[:500]  # Limit response body
            )
            
        except httpx.TimeoutException:
            return WebhookTestResponse(
                success=False,
                error_message="Request timed out"
            )
        except Exception as e:
            return WebhookTestResponse(
                success=False,
                error_message=str(e)
            )
    
    async def list_webhook_deliveries(
        self,
        webhook_id: str,
        limit: int = 100,
        is_success: Optional[bool] = None
    ) -> WebhookDeliveryListResponse:
        """List recent delivery attempts for a webhook."""
        query = select(WebhookDelivery).where(
            WebhookDelivery.webhook_id == webhook_id
        )
        
        if is_success is not None:
            query = query.where(WebhookDelivery.is_success == is_success)
        
        query = query.order_by(desc(WebhookDelivery.created_at)).limit(limit)
        
        result = await self.db.execute(query)
        deliveries = result.scalars().all()
        
        return WebhookDeliveryListResponse(
            deliveries=[
                WebhookDeliveryResponse(**delivery.to_dict())
                for delivery in deliveries
            ],
            total=len(deliveries)
        )
    
    @staticmethod
    def event_matches(event_type: str, patterns: List[str]) -> bool:
        """Whether a webhook subscribed to ``patterns`` hears ``event_type``."""
        for pattern in patterns or []:
            if pattern == "*" or pattern == event_type:
                return True
            if pattern.endswith("*") and event_type.startswith(pattern[:-1]):
                return True
        return False

    async def send_due(self, webhook: Webhook, delivery: WebhookDelivery) -> bool:
        """One attempt at a queued delivery (`services.outbound_webhooks` queues and claims it).

        Success marks it delivered. A failure records why and, while attempts remain, when to try
        again (``retry_delay_seconds`` times the attempt); then it stops. The URL passes the SSRF
        check here, at send time, and the client connects only to the address that check approved.
        Returns whether it was delivered."""
        payload = delivery.payload
        body = json.dumps(payload, sort_keys=True).encode("utf-8")  # the bytes the signature covers
        start_time = datetime.utcnow()
        delivery.error_message = None
        try:
            headers = self._prepare_headers(webhook, payload)
            validate_outbound_url(webhook.url)
            response = await self.http_client.post(
                webhook.url, content=body, headers=headers, timeout=webhook.timeout_seconds)
            delivery.status_code = response.status_code
            delivery.response_time_ms = int((datetime.utcnow() - start_time).total_seconds() * 1000)
            delivery.response_body = response.text[:2000]
            delivery.is_success = response.status_code < 300
            if not delivery.is_success:
                delivery.error_message = f"HTTP {response.status_code}"
        except httpx.TimeoutException:
            delivery.is_success = False
            delivery.error_message = "Request timed out"
        except Exception as e:
            delivery.is_success = False
            delivery.error_message = f"{type(e).__name__}: {e}"[:500]
            logger.warning("Webhook %s delivery %s not sent: %s", webhook.id, delivery.id, type(e).__name__)

        now = datetime.utcnow()
        webhook.last_triggered_at = now
        webhook.total_deliveries = (webhook.total_deliveries or 0) + 1
        if delivery.is_success:
            delivery.delivered_at = now
            delivery.next_retry_at = None
            webhook.last_success_at = now
            webhook.consecutive_failures = 0
        else:
            webhook.last_failure_at = now
            webhook.consecutive_failures = (webhook.consecutive_failures or 0) + 1
            webhook.total_failures = (webhook.total_failures or 0) + 1
            if delivery.attempt_number < (webhook.max_retries or 0):
                delivery.next_retry_at = now + timedelta(
                    seconds=(webhook.retry_delay_seconds or 60) * delivery.attempt_number)
            else:
                delivery.next_retry_at = None
            if webhook.consecutive_failures >= (webhook.failure_threshold or 10):
                webhook.is_active = False
                webhook.disabled_reason = f"{webhook.consecutive_failures} deliveries in a row failed"
                logger.warning("Webhook %s disabled after %d failed deliveries in a row",
                               webhook.id, webhook.consecutive_failures)
        return bool(delivery.is_success)

    def _prepare_headers(self, webhook: Webhook, payload: Dict[str, Any]) -> Dict[str, str]:
        """Prepare headers for webhook request."""
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "AICtrlNet/1.0",
            "X-Webhook-Event": payload.get("event", ""),
            "X-Webhook-Delivery": str(webhook.total_deliveries + 1)
        }
        
        # Add custom headers: encrypted since PQ-2; a row written before keeps them
        # in custom_headers until rotate_encryption_keys.py moves them.
        if webhook.auth_value_encrypted:
            headers.update(decrypt_data(webhook.auth_value_encrypted))
        elif webhook.custom_headers:
            headers.update(webhook.custom_headers)
        
        # Add HMAC signature if secret is configured
        if webhook.secret:
            signature = self._calculate_signature(self._signing_secret(webhook.secret), payload)
            headers["X-Webhook-Signature"] = signature
        
        return headers
    
    @staticmethod
    def _signing_secret(stored: str) -> str:
        """The signing secret. Encrypted since PQ-2; a value that doesn't decrypt is
        one written in clear before, which the rotation script encrypts."""
        try:
            secret = decrypt_data(stored)
        except ValueError:
            return stored
        return secret if isinstance(secret, str) else stored

    def _calculate_signature(self, secret: str, payload: Dict[str, Any]) -> str:
        """Calculate HMAC-SHA256 signature for payload."""
        payload_bytes = json.dumps(payload, sort_keys=True).encode('utf-8')
        signature = hmac.new(
            secret.encode('utf-8'),
            payload_bytes,
            hashlib.sha256
        ).hexdigest()
        return f"sha256={signature}"