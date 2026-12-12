"""Notification node implementation for sending notifications."""

import copy
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime
import json

from ..base_node import BaseNode
from ..models import NodeConfig
from ..template_utils import resolve_templates, get_adapter_credentials_for_tenant
from events.event_bus import event_bus
from adapters.registry import adapter_registry
from adapters.models import AdapterConfig, AdapterCategory, AdapterRequest


logger = logging.getLogger(__name__)


def _raising(request):
    """A send goes through handle_request (attempted once: not idempotent) and raises the adapter's
    own exception, as the direct call did: an adapter that fails aborts the send and fails the step
    to on_error, rather than becoming a quiet per-recipient failure."""
    request.raise_errors = True
    return request


class NotificationNode(BaseNode):
    """Node for sending notifications through various channels.

    Supports:
    - Email notifications
    - SMS notifications (via Twilio adapter)
    - Slack messages
    - Discord messages
    - WhatsApp messages
    - Telegram messages
    - Webhook notifications
    - Push notifications
    - In-app notifications
    """
    
    async def execute(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the notification node. Returns output dict for BaseNode.run() to wrap."""
        # Stash the executing org for credential resolution in _create_adapter
        # (the _send_* helpers don't thread context through). The send-fallback
        # user gates dry_run_if_unconnected — user-owned rows only, never shared.
        self._tenant_id = context.get("tenant_id")
        from ..template_utils import resolve_send_fallback_user
        self._send_fallback_user = resolve_send_fallback_user(context)

        # Build template context and resolve templates in parameters. Always from
        # the step's configured parameters, into this node's own copy of its config:
        # the config object is shared (the executor passes the workflow's node
        # config), and resolving parameters that already hold substituted upstream
        # data again, on a retry or re-run, would expand {{env.X}} carried in that data.
        if getattr(self, "_configured_parameters", None) is None:
            self._configured_parameters = copy.deepcopy(dict(self.config.parameters))
        tmpl_ctx = {"input_data": input_data, **input_data}
        resolved_params = resolve_templates(copy.deepcopy(self._configured_parameters), tmpl_ctx)
        self.config = self.config.model_copy(update={"parameters": resolved_params})

        # Get notification configuration
        channel = self.config.parameters.get("channel", "email")

        # Under PHI mode only a de-identified nudge (counts and a sign-in link)
        # may leave HitLai, on an allowlisted channel (core/phi_outbound.py).
        # A step that declares `nudge` sends that and nothing else; any other
        # message is refused, visibly, without failing the run.
        from core.phi_outbound import DeidentifiedNudge, refusal_for

        nudge_spec = self.config.parameters.get("nudge")
        message = DeidentifiedNudge(**nudge_spec) if isinstance(nudge_spec, dict) else \
            self.config.parameters.get("message")
        refused = refusal_for(channel, message)
        if refused:
            logger.warning("Notification step %s refused: %s", self.config.id, refused)
            return {"notification_sent": False, "channel": channel, "refused": refused}
        if isinstance(message, DeidentifiedNudge):
            rendered = message.render()
            self.config.parameters.update({"message": rendered, "body": rendered, "subject": "HitLai"})

        # Node-level dry-run: workflows that run in `dry_run=false` at the
        # workflow level can still mark individual side-effect nodes as
        # dry-run via their config (the workflow-level dry-run interceptor
        # in base_node.py only fires when the workflow is dry-run). The
        # Txley demo workflow uses this for `send-response` — workflow is
        # live so the human-review approval gate engages, but the final
        # email send is intercepted to avoid wiring SMTP credentials for
        # the demo. Honor either spelling (`is_dry_run` or `dry_run`).
        node_dry_run = self.config.parameters.get("is_dry_run")
        if node_dry_run is None:
            node_dry_run = self.config.parameters.get("dry_run", False)
        if node_dry_run:
            recipients = self._get_recipients(input_data)
            message = self._build_message(input_data, context)
            logger.info(
                "Notification node %s: node-level dry-run, skipping %s send to %d recipient(s)",
                self.config.id, channel, len(recipients),
            )
            return {
                "channel": channel,
                "sent_to": [str(r) for r in recipients],
                "skipped": True,
                "_dry_run": True,
                "message_subject": message.get("subject"),
                "message_body": message.get("body"),
            }

        # Resolve adapter from config (UI sets this) or use channel-specific default.
        # The frontend stores a unified "adapter" parameter; map it to the
        # per-channel parameter name that each _send_* method already reads.
        adapter_override = self.config.parameters.get("adapter")
        if adapter_override:
            channel_adapter_keys = {
                "email": "email_adapter",
                "sms": "sms_adapter",
                "slack": "slack_adapter",
                "discord": "discord_adapter",
                "whatsapp": "whatsapp_adapter",
                "telegram": "telegram_adapter",
                "push": "push_adapter",
            }
            key = channel_adapter_keys.get(channel)
            if key:
                self.config.parameters[key] = adapter_override

        recipients = self._get_recipients(input_data)
        message = self._build_message(input_data, context)

        # For channels that can work without explicit recipients, allow empty list
        if not recipients and channel in ("in_app", "webhook"):
            logger.warning(
                f"Notification node {self.config.id}: no recipients for "
                f"channel={channel} — logging message and skipping send."
            )
            return {
                "channel": channel,
                "sent_to": [],
                "skipped": True,
                "message_subject": message.get("subject"),
                "message_body": message.get("body"),
            }

        # Send notification based on channel
        if channel == "email":
            output_data = await self._send_email(recipients, message)
        elif channel == "sms":
            output_data = await self._send_sms(recipients, message)
        elif channel == "slack":
            output_data = await self._send_slack(recipients, message)
        elif channel == "discord":
            output_data = await self._send_discord(recipients, message)
        elif channel == "whatsapp":
            output_data = await self._send_whatsapp(recipients, message)
        elif channel == "telegram":
            output_data = await self._send_telegram(recipients, message)
        elif channel == "webhook":
            output_data = await self._send_webhook(recipients, message)
        elif channel == "push":
            output_data = await self._send_push(recipients, message)
        elif channel == "in_app":
            output_data = await self._send_in_app(recipients, message)
        elif channel == "multi":
            output_data = await self._send_multi_channel(recipients, message)
        else:
            raise ValueError(f"Unsupported notification channel: {channel}")

        # Publish completion event
        await event_bus.publish(
            "node.executed",
            {
                "node_id": self.config.id,
                "node_type": "notification",
                "channel": channel,
                "recipients_count": len(recipients)
            }
        )

        return output_data
    
    async def _create_adapter(self, adapter_class, adapter_id: str, credentials: dict = None):
        """Create adapter instance with proper AdapterConfig + credentials.

        Credentials resolve through the tenant-scoped getter (org's own key →
        shared/free-tier key → adapter env fallback) so one org's key never
        leaks to another via the previously-unscoped global lookup.
        """
        if credentials is None:
            credentials = await get_adapter_credentials_for_tenant(
                adapter_id,
                getattr(self, "_tenant_id", None),
                getattr(self, "_send_fallback_user", None),
            ) or {}
        config = AdapterConfig(
            name=adapter_id,
            category=AdapterCategory.COMMUNICATION,
            version="1.0.0",
            description=f"Notification adapter: {adapter_id}",
            api_key=credentials.get("api_key"),
            credentials=credentials,
        )
        adapter = adapter_class(config)
        # Start the adapter: initialize (HTTP client, credential check) and mark it ready, so sends go
        # through handle_request (attempted once: a send is not idempotent).
        await adapter.start()
        return adapter

    def _get_recipients(self, input_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get notification recipients."""
        # Get from configuration or input
        recipients = self.config.parameters.get("recipients", [])
        if "recipients" in input_data:
            recipients = input_data["recipients"]
        
        # Ensure recipients is a list
        if not isinstance(recipients, list):
            recipients = [recipients]
        
        # Normalize recipient format
        normalized = []
        for recipient in recipients:
            if isinstance(recipient, str):
                # Simple string recipient (email, phone, etc.)
                normalized.append({"address": recipient})
            elif isinstance(recipient, dict):
                # Already formatted
                normalized.append(recipient)
        
        if not normalized:
            logger.warning(f"Notification node {self.config.id}: no recipients resolved")

        return normalized
    
    def _build_message(self, input_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Build notification message."""
        # Get message components
        subject = self.config.parameters.get("subject") or input_data.get("subject", "Notification")
        body = self.config.parameters.get("body") or input_data.get("body", "")

        # Resolve {{dotted.path}} template variables in subject and body.
        # {{env.X}} stays unresolved here: configured placeholders were resolved
        # in execute(), and anything still in the text now came from upstream
        # data (or is the raw input body), which must never pull a secret out.
        tmpl_ctx = {"input_data": input_data, **input_data, **context}
        subject = resolve_templates(subject, tmpl_ctx, allow_env=False)
        body = resolve_templates(body, tmpl_ctx, allow_env=False)

        # Build message structure
        message = {
            "subject": subject,
            "body": body,
            "type": self.config.parameters.get("message_type", "text"),
            "priority": self.config.parameters.get("priority", "normal"),
            "metadata": {
                "workflow_id": context.get("workflow_id"),
                "node_id": self.config.id,
                "timestamp": datetime.utcnow().isoformat()
            }
        }
        
        # Add optional fields
        if self.config.parameters.get("attachments"):
            message["attachments"] = self.config.parameters["attachments"]
        if self.config.parameters.get("actions"):
            message["actions"] = self.config.parameters["actions"]
        if self.config.parameters.get("data"):
            message["data"] = self.config.parameters["data"]
        
        return message
    
    async def _send_email(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send email notification."""
        # Get email adapter
        adapter_id = self.config.parameters.get("email_adapter", "email")
        # Get adapter class from registry
        adapter_class = adapter_registry.get_adapter_class(adapter_id)
        if not adapter_class:
            raise ValueError(f"Email adapter '{adapter_id}' not found")

        # dry-run-if-unconnected (opt-in): when this node sets dry_run_if_unconnected and
        # the running user (or workflow owner) has NO credentials of their own for the
        # email adapter, simulate instead of letting EmailAdapter raise "SMTP username and
        # password are required". This lets the same template send for real for a user who
        # configured an email adapter (Bodaty / SendGrid) and safely no-op for everyone
        # else (the cohort room-of-20), mirroring the `adapter` node's fallback. The gate
        # is user-owned-row-only — the tenant-scoped getter's shared-row fall-through
        # would satisfy every self-serve tenant on SaaS (all share DEFAULT_TENANT).
        gated_creds = None
        if self.config.parameters.get("dry_run_if_unconnected"):
            from ..template_utils import get_adapter_credentials_for_user
            gated_creds = await get_adapter_credentials_for_user(
                adapter_id, getattr(self, "_send_fallback_user", None)
            )
            if not gated_creds:
                to_addresses = [r.get("address") or r.get("email") for r in recipients]
                to_addresses = [addr for addr in to_addresses if addr]
                logger.info(
                    "Notification node %s: email adapter '%s' not configured for tenant -> dry-run",
                    self.config.id, adapter_id,
                )
                return {
                    "channel": "email",
                    "_dry_run": True,
                    "_not_connected": True,
                    "sent_to": [],
                    "would_send": {
                        "to": to_addresses,
                        "subject": message["subject"],
                        "body": message["body"],
                    },
                    "adapters_used": [adapter_id],
                }

        # Create adapter instance. A gated send uses the user-owned credentials
        # that justified it; ungated sends keep the tenant-scoped resolution.
        adapter = await self._create_adapter(adapter_class, adapter_id, credentials=gated_creds)

        # Prepare email addresses
        to_addresses = [r.get("address") or r.get("email") for r in recipients]
        to_addresses = [addr for addr in to_addresses if addr]  # Filter None values

        # Build email request
        request = AdapterRequest(
            capability="send_email",
            parameters={
                "to": to_addresses,
                "subject": message["subject"],
                "body": message["body"],
                "html": message["type"] == "html",
                "attachments": message.get("attachments", []),
                "from": self.config.parameters.get("from_email"),
                "reply_to": self.config.parameters.get("reply_to")
            }
        )
        
        # Send email
        response = await adapter.handle_request(_raising(request))
        
        if response.status == "error":
            raise Exception(f"Email sending failed: {response.error}")
        
        return {
            "channel": "email",
            "sent_to": to_addresses,
            "message_id": response.data.get("message_id"),
            "adapters_used": [adapter_id]
        }
    
    async def _send_sms(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send SMS notification."""
        # For SMS, we'll use a webhook adapter to call SMS service
        adapter_id = self.config.parameters.get("sms_adapter", "webhook")
        # Get adapter class from registry
        adapter_class = adapter_registry.get_adapter_class(adapter_id)
        if not adapter_class:
            raise ValueError(f"SMS adapter '{adapter_id}' not found")
        
        # Create adapter instance
        adapter = await self._create_adapter(adapter_class, adapter_id)
        
        # Prepare phone numbers
        phone_numbers = [r.get("address") or r.get("phone") for r in recipients]
        phone_numbers = [num for num in phone_numbers if num]  # Filter None values
        
        # Build SMS request (using webhook to SMS gateway)
        sms_endpoint = self.config.parameters.get("sms_endpoint")
        if not sms_endpoint:
            raise ValueError("sms_endpoint is required for SMS notifications")
        
        results = []
        for phone in phone_numbers:
            request = AdapterRequest(
                capability="webhook",
                parameters={
                    "url": sms_endpoint,
                    "method": "POST",
                    "body": {
                        "to": phone,
                        "message": message["body"][:160],  # SMS limit
                        "from": self.config.parameters.get("from_phone")
                    }
                }
            )
            
            response = await adapter.handle_request(_raising(request))
            results.append({
                "phone": phone,
                "success": response.status != "error",
                "error": response.error if response.status == "error" else None
            })
        
        successful = sum(1 for r in results if r["success"])
        
        return {
            "channel": "sms",
            "sent_to": phone_numbers,
            "results": results,
            "successful": successful,
            "failed": len(results) - successful,
            "adapters_used": [adapter_id]
        }
    
    async def _send_slack(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send Slack notification."""
        # Get Slack adapter
        adapter_id = self.config.parameters.get("slack_adapter", "slack")
        # Get adapter class from registry
        adapter_class = adapter_registry.get_adapter_class(adapter_id)
        if not adapter_class:
            raise ValueError(f"Slack adapter '{adapter_id}' not found")
        
        # Create adapter instance
        adapter = await self._create_adapter(adapter_class, adapter_id)
        
        # Prepare channels/users
        targets = []
        for r in recipients:
            target = r.get("address") or r.get("channel") or r.get("user")
            if target:
                targets.append(target)
        
        # Send to each target
        results = []
        for target in targets:
            # Determine if target is channel or user
            is_channel = target.startswith("#") or target.startswith("C")
            
            request = AdapterRequest(
                capability="send_message",
                parameters={
                    "channel": target if is_channel else None,
                    "user": target if not is_channel else None,
                    "text": message["body"],
                    "attachments": self._convert_to_slack_attachments(message),
                    "thread_ts": self.config.parameters.get("thread_ts")
                }
            )
            
            response = await adapter.handle_request(_raising(request))
            results.append({
                "target": target,
                "success": response.status != "error",
                "error": response.error if response.status == "error" else None,
                "ts": response.data.get("ts") if response.status != "error" else None
            })
        
        successful = sum(1 for r in results if r["success"])
        
        return {
            "channel": "slack",
            "sent_to": targets,
            "results": results,
            "successful": successful,
            "failed": len(results) - successful,
            "adapters_used": [adapter_id]
        }
    
    async def _send_discord(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send Discord notification."""
        # Get Discord adapter
        adapter_id = self.config.parameters.get("discord_adapter", "discord")
        # Get adapter class from registry
        adapter_class = adapter_registry.get_adapter_class(adapter_id)
        if not adapter_class:
            raise ValueError(f"Discord adapter '{adapter_id}' not found")
        
        # Create adapter instance
        adapter = await self._create_adapter(adapter_class, adapter_id)
        
        # Prepare channels
        channels = []
        for r in recipients:
            channel = r.get("address") or r.get("channel")
            if channel:
                channels.append(channel)
        
        # Send to each channel
        results = []
        for channel in channels:
            request = AdapterRequest(
                capability="send_message",
                parameters={
                    "channel_id": channel,
                    "content": message["body"],
                    "embed": self._convert_to_discord_embed(message) if message["type"] != "text" else None
                }
            )
            
            response = await adapter.handle_request(_raising(request))
            results.append({
                "channel": channel,
                "success": response.status != "error",
                "error": response.error if response.status == "error" else None,
                "message_id": response.data.get("id") if response.status != "error" else None
            })
        
        successful = sum(1 for r in results if r["success"])
        
        return {
            "channel": "discord",
            "sent_to": channels,
            "results": results,
            "successful": successful,
            "failed": len(results) - successful,
            "adapters_used": [adapter_id]
        }
    
    async def _send_whatsapp(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send WhatsApp notification via WhatsApp adapter."""
        adapter_id = self.config.parameters.get("whatsapp_adapter", "whatsapp")
        adapter_class = adapter_registry.get_adapter_class(adapter_id)
        if not adapter_class:
            raise ValueError(f"WhatsApp adapter '{adapter_id}' not found")

        adapter = await self._create_adapter(adapter_class, adapter_id)

        phone_numbers = [r.get("address") or r.get("phone") for r in recipients]
        phone_numbers = [p for p in phone_numbers if p]

        results = []
        for phone in phone_numbers:
            # Use template message if specified (required for 24-hour window)
            template_name = self.config.parameters.get("whatsapp_template")
            if template_name:
                request = AdapterRequest(
                    capability="send_template",
                    parameters={
                        "to": phone,
                        "template_name": template_name,
                        "language": self.config.parameters.get("whatsapp_language", "en"),
                        "components": self.config.parameters.get("whatsapp_components", []),
                    }
                )
            else:
                request = AdapterRequest(
                    capability="send_message",
                    parameters={
                        "to": phone,
                        "text": message["body"],
                    }
                )

            response = await adapter.handle_request(_raising(request))
            results.append({
                "phone": phone,
                "success": response.status != "error",
                "error": response.error if response.status == "error" else None,
                "message_id": response.data.get("message_id") if response.status != "error" else None,
            })

        successful = sum(1 for r in results if r["success"])

        return {
            "channel": "whatsapp",
            "sent_to": phone_numbers,
            "results": results,
            "successful": successful,
            "failed": len(results) - successful,
            "adapters_used": [adapter_id],
        }

    async def _send_telegram(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send Telegram notification via Telegram adapter."""
        adapter_id = self.config.parameters.get("telegram_adapter", "telegram")
        adapter_class = adapter_registry.get_adapter_class(adapter_id)
        if not adapter_class:
            raise ValueError(f"Telegram adapter '{adapter_id}' not found")

        adapter = await self._create_adapter(adapter_class, adapter_id)

        chat_ids = [r.get("address") or r.get("chat_id") for r in recipients]
        chat_ids = [c for c in chat_ids if c]

        results = []
        for chat_id in chat_ids:
            parse_mode = self.config.parameters.get("telegram_parse_mode", "HTML")
            request = AdapterRequest(
                capability="send_message",
                parameters={
                    "chat_id": chat_id,
                    "text": message["body"],
                    "parse_mode": parse_mode,
                }
            )

            response = await adapter.handle_request(_raising(request))
            results.append({
                "chat_id": chat_id,
                "success": response.status != "error",
                "error": response.error if response.status == "error" else None,
                "message_id": response.data.get("message_id") if response.status != "error" else None,
            })

        successful = sum(1 for r in results if r["success"])

        return {
            "channel": "telegram",
            "sent_to": chat_ids,
            "results": results,
            "successful": successful,
            "failed": len(results) - successful,
            "adapters_used": [adapter_id],
        }

    async def _send_webhook(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send webhook notification via direct HTTP POST."""
        import httpx

        # Collect webhook URLs from recipients
        urls = []
        for r in recipients:
            url = r.get("address") or r.get("url") or r.get("webhook")
            if url:
                urls.append(url)

        if not urls:
            logger.warning(f"Webhook notification {self.config.id}: no valid URLs found, logging payload only")
            return {
                "channel": "webhook",
                "sent_to": [],
                "skipped": True,
                "message_subject": message.get("subject"),
                "message_body": message.get("body"),
                "webhook_fields": self.config.parameters.get("webhook_fields", {}),
            }

        # Send to each webhook URL
        results = []
        headers = {"Content-Type": "application/json"}
        headers.update(self.config.parameters.get("webhook_headers", {}))

        from core.ssrf import pin_user_client, validate_user_destination

        # Recipient URLs are checked below (public, or a private host:port the operator listed),
        # and the client dials only checked addresses.
        async with pin_user_client(httpx.AsyncClient(timeout=30, follow_redirects=False)) as client:
            for url in urls:
                payload = {
                    "notification": {
                        "subject": message.get("subject"),
                        "body": message.get("body"),
                        "type": message.get("type"),
                        "priority": message.get("priority"),
                    }
                }
                if self.config.parameters.get("webhook_fields"):
                    payload.update(self.config.parameters["webhook_fields"])

                try:
                    validate_user_destination(url)  # security #5c: recipient-supplied URL, block internal targets
                    resp = await client.post(url, json=payload, headers=headers)
                    results.append({
                        "url": url,
                        "success": resp.is_success,
                        "status_code": resp.status_code,
                        "error": None if resp.is_success else resp.text[:200],
                    })
                except Exception as exc:
                    results.append({
                        "url": url,
                        "success": False,
                        "status_code": None,
                        "error": str(exc),
                    })

        successful = sum(1 for r in results if r["success"])

        return {
            "channel": "webhook",
            "sent_to": urls,
            "results": results,
            "successful": successful,
            "failed": len(results) - successful,
        }
    
    async def _send_push(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send push notification."""
        # Push notifications would typically use a service like Firebase, OneSignal, etc.
        # For now, we'll use webhook adapter to call push service
        
        push_endpoint = self.config.parameters.get("push_endpoint")
        if not push_endpoint:
            raise ValueError("push_endpoint is required for push notifications")
        
        # Get webhook adapter
        adapter_id = self.config.parameters.get("push_adapter", "webhook")
        # Get adapter class from registry
        adapter_class = adapter_registry.get_adapter_class(adapter_id)
        if not adapter_class:
            raise ValueError(f"Push adapter '{adapter_id}' not found")
        
        # Create adapter instance
        adapter = await self._create_adapter(adapter_class, adapter_id)
        
        # Prepare device tokens
        tokens = []
        for r in recipients:
            token = r.get("address") or r.get("token") or r.get("device_token")
            if token:
                tokens.append(token)
        
        # Send push notification request
        request = AdapterRequest(
            capability="webhook",
            parameters={
                "url": push_endpoint,
                "method": "POST",
                "body": {
                    "tokens": tokens,
                    "notification": {
                        "title": message["subject"],
                        "body": message["body"],
                        "data": message.get("data", {}),
                        "priority": message["priority"]
                    }
                },
                "headers": self.config.parameters.get("push_headers", {})
            }
        )
        
        response = await adapter.handle_request(_raising(request))
        
        if response.status == "error":
            raise Exception(f"Push notification failed: {response.error}")
        
        return {
            "channel": "push",
            "sent_to": tokens,
            "batch_id": response.data.get("batch_id"),
            "adapters_used": [adapter_id]
        }
    
    async def _send_in_app(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send in-app notification."""
        # In-app notifications are typically stored in database and shown in UI
        # We'll publish an event for the application to handle
        
        user_ids = []
        for r in recipients:
            user_id = r.get("address") or r.get("user_id") or r.get("id")
            if user_id:
                user_ids.append(user_id)
        
        # Publish in-app notification events
        for user_id in user_ids:
            await event_bus.publish(
                "notification.in_app",
                {
                    "user_id": user_id,
                    "notification": {
                        "id": f"notif-{datetime.utcnow().timestamp()}",
                        "subject": message["subject"],
                        "body": message["body"],
                        "type": message["type"],
                        "priority": message["priority"],
                        "actions": message.get("actions", []),
                        "data": message.get("data", {}),
                        "created_at": datetime.utcnow().isoformat(),
                        "read": False
                    }
                }
            )
        
        return {
            "channel": "in_app",
            "sent_to": user_ids,
            "events_published": len(user_ids)
        }
    
    async def _send_multi_channel(self, recipients: List[Dict[str, Any]], message: Dict[str, Any]) -> Dict[str, Any]:
        """Send notification through multiple channels."""
        channels = self.config.parameters.get("channels", ["email", "slack"])
        results = {}
        all_adapters = []
        
        for channel in channels:
            try:
                # Route to appropriate channel handler
                if channel == "email":
                    result = await self._send_email(recipients, message)
                elif channel == "sms":
                    result = await self._send_sms(recipients, message)
                elif channel == "slack":
                    result = await self._send_slack(recipients, message)
                elif channel == "discord":
                    result = await self._send_discord(recipients, message)
                elif channel == "whatsapp":
                    result = await self._send_whatsapp(recipients, message)
                elif channel == "telegram":
                    result = await self._send_telegram(recipients, message)
                elif channel == "webhook":
                    result = await self._send_webhook(recipients, message)
                elif channel == "push":
                    result = await self._send_push(recipients, message)
                elif channel == "in_app":
                    result = await self._send_in_app(recipients, message)
                else:
                    result = {"error": f"Unsupported channel: {channel}"}
                
                results[channel] = result
                all_adapters.extend(result.get("adapters_used", []))
                
            except Exception as e:
                results[channel] = {"error": str(e)}
        
        # Calculate success metrics
        successful_channels = sum(1 for r in results.values() if "error" not in r)
        total_channels = len(channels)
        
        return {
            "channel": "multi",
            "channels": channels,
            "results": results,
            "successful_channels": successful_channels,
            "failed_channels": total_channels - successful_channels,
            "adapters_used": list(set(all_adapters))  # Unique adapters
        }
    
    def _convert_to_slack_attachments(self, message: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert message to Slack attachments format."""
        attachments = []
        
        if message.get("attachments"):
            # Convert generic attachments to Slack format
            for att in message["attachments"]:
                slack_att = {
                    "fallback": att.get("title", "Attachment"),
                    "title": att.get("title"),
                    "text": att.get("text"),
                    "color": att.get("color", "good")
                }
                if att.get("fields"):
                    slack_att["fields"] = att["fields"]
                attachments.append(slack_att)
        
        if message.get("actions"):
            # Add action buttons
            actions_att = {
                "fallback": "Actions",
                "callback_id": f"notification_{self.config.id}",
                "actions": [
                    {
                        "name": action.get("name", f"action_{i}"),
                        "text": action.get("label", action.get("name")),
                        "type": "button",
                        "value": action.get("value", action.get("name"))
                    }
                    for i, action in enumerate(message["actions"])
                ]
            }
            attachments.append(actions_att)
        
        return attachments
    
    def _convert_to_discord_embed(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Convert message to Discord embed format."""
        embed = {
            "title": message["subject"],
            "description": message["body"],
            "timestamp": datetime.utcnow().isoformat(),
            "color": self._get_discord_color(message["priority"])
        }
        
        if message.get("attachments"):
            # Add fields from attachments
            fields = []
            for att in message["attachments"]:
                if att.get("fields"):
                    for field in att["fields"]:
                        fields.append({
                            "name": field.get("title", "Field"),
                            "value": field.get("value", ""),
                            "inline": field.get("inline", True)
                        })
            if fields:
                embed["fields"] = fields
        
        return embed
    
    def _get_discord_color(self, priority: str) -> int:
        """Get Discord color based on priority."""
        colors = {
            "low": 0x2ECC71,     # Green
            "normal": 0x3498DB,   # Blue
            "high": 0xF39C12,     # Orange
            "urgent": 0xE74C3C    # Red
        }
        return colors.get(priority, 0x3498DB)  # Default to blue
    
    def validate_config(self) -> bool:
        """Validate node configuration."""
        channel = self.config.parameters.get("channel")
        if not channel:
            raise ValueError("channel parameter is required")
        
        valid_channels = [
            "email", "sms", "slack", "discord", "whatsapp", "telegram",
            "webhook", "push", "in_app", "multi"
        ]
        
        if channel not in valid_channels:
            raise ValueError(f"Invalid channel: {channel}. Must be one of {valid_channels}")
        
        # Validate channel-specific requirements
        if channel == "sms" and not self.config.parameters.get("sms_endpoint"):
            raise ValueError("sms_endpoint is required for SMS notifications")
        elif channel == "push" and not self.config.parameters.get("push_endpoint"):
            raise ValueError("push_endpoint is required for push notifications")
        elif channel == "multi" and not self.config.parameters.get("channels"):
            raise ValueError("channels list is required for multi-channel notifications")
        
        return True