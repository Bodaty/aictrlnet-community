"""Email adapter implementation."""

import asyncio
import logging
from typing import Any, Dict, List, Optional
import aiosmtplib

from core import ssrf
import httpx
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import base64
import json
from datetime import datetime

from adapters.base_adapter import BaseAdapter
from adapters.models import (
    AdapterCapability, AdapterRequest, AdapterResponse,
    AdapterConfig, AdapterCategory
)
from core.staged_files import StagedFileRefused, read_staged_file
from events.event_bus import event_bus


logger = logging.getLogger(__name__)


class EmailAdapter(BaseAdapter):
    """Adapter for email integration via SMTP."""
    
    def __init__(self, config: AdapterConfig):
        # Ensure category is set correctly
        config.category = AdapterCategory.COMMUNICATION
        super().__init__(config)
        
        # Discovery mode support
        self.discovery_only = config.custom_config.get("discovery_only", False) if config.custom_config else False
        
        # SMTP configuration
        self.smtp_host = config.credentials.get("smtp_host", "smtp.gmail.com") if config.credentials else "smtp.gmail.com"
        self.smtp_port = config.credentials.get("smtp_port", 587) if config.credentials else 587
        self.smtp_username = (config.credentials.get("smtp_username") or config.api_key) if config.credentials else None
        self.smtp_password = (config.credentials.get("smtp_password") or config.api_secret) if config.credentials else None
        self.smtp_use_tls = config.credentials.get("smtp_use_tls", True) if config.credentials else True
        
        # Sender configuration
        self.default_from_email = config.credentials.get("from_email", self.smtp_username) if config.credentials else None
        self.default_from_name = config.credentials.get("from_name", "AICtrlNet") if config.credentials else "AICtrlNet"
        
        # Provider: "smtp" (default) or "sendgrid"
        creds = config.credentials or {}
        self.provider = creds.get("provider", "smtp")
        self.sendgrid_api_key = creds.get("api_key") or config.api_key
        
        # An smtp_host other than the deployment's own SMTP_HOST (a user's adapter config, a
        # channel binding's credentials) must be one the server may reach (core/ssrf.py).
        self._user_supplied_host = self._is_user_host(creds.get("smtp_host"))
        if self._user_supplied_host and not self.discovery_only and self.provider != "sendgrid":
            self._check_smtp_host()

        # Skip validation in discovery mode
        if not self.discovery_only:
            if self.provider == "sendgrid":
                if not self.sendgrid_api_key or not self.default_from_email:
                    raise ValueError("SendGrid api_key and from_email are required")
            elif not self.smtp_username or not self.smtp_password:
                raise ValueError("SMTP username and password are required")
    
    @staticmethod
    def _is_user_host(host: Optional[str]) -> bool:
        if not host:
            return False
        import core.config

        operator_host = (getattr(core.config.get_settings(), "SMTP_HOST", "") or "").strip().lower()
        return host.strip().lower() != operator_host

    def _check_smtp_host(self) -> None:
        """Refuse a user's host when the adapter is built; each connection checks it again."""
        if self._user_supplied_host:
            ssrf.check_user_host(self.smtp_host, int(self.smtp_port or 0))

    async def _smtp_client(self, timeout: Optional[float] = None) -> aiosmtplib.SMTP:
        """The SMTP client for this adapter's server.

        A user's host is checked again and dialled at the address the check approved
        (core/ssrf.py): aiosmtplib gets that socket and the name, and TLS, implicit or STARTTLS,
        verifies the certificate for the name. Giving aiosmtplib the name alone let it look the
        name up a second time, so a DNS answer that changed after the check moved the connection
        and the login (5 Dec 2026). The deployment's own SMTP_HOST is dialled by name.
        """
        options: Dict[str, Any] = {"hostname": self.smtp_host, "use_tls": self.smtp_use_tls}
        if timeout is not None:
            options["timeout"] = timeout
        if not self._user_supplied_host:
            return aiosmtplib.SMTP(port=self.smtp_port, **options)
        port = int(self.smtp_port or 0)
        address = ssrf.check_user_host(self.smtp_host, port)
        sock = await ssrf.open_pinned_socket(address, port, timeout=timeout or 60)
        try:
            return aiosmtplib.SMTP(sock=sock, **options)
        except BaseException:
            sock.close()
            raise

    async def initialize(self) -> None:
        """Initialize the email adapter."""
        # Skip initialization in discovery mode
        if self.discovery_only:
            logger.info("Email adapter initialized in discovery mode")
            return
        
        if self.provider == "sendgrid":
            logger.info("Email adapter initialized with SendGrid")
            return
        
        # Test SMTP connection
        try:
            async with await self._smtp_client() as smtp:
                await smtp.login(self.smtp_username, self.smtp_password)
                
            logger.info(f"Email adapter initialized with {self.smtp_host}:{self.smtp_port}")
        except Exception as e:
            logger.error(f"Failed to initialize email adapter: {type(e).__name__}")
            raise
    
    async def shutdown(self) -> None:
        """Shutdown the adapter."""
        logger.info("Email adapter shutdown")
    
    def get_capabilities(self) -> List[AdapterCapability]:
        """Return email adapter capabilities."""
        return [
            AdapterCapability(
                name="send_email",
                description="Send an email message",
                category="messaging",
                parameters={
                    "to": {"type": "string|array", "description": "Recipient email address(es)"},
                    "subject": {"type": "string", "description": "Email subject"},
                    "body": {"type": "string", "description": "Email body (plain text or HTML)"},
                    "body_html": {"type": "string", "description": "HTML body (optional, overrides body)"},
                    "cc": {"type": "string|array", "description": "CC recipients"},
                    "bcc": {"type": "string|array", "description": "BCC recipients"},
                    "from_email": {"type": "string", "description": "Override sender email"},
                    "from_name": {"type": "string", "description": "Override sender name"},
                    "reply_to": {"type": "string", "description": "Reply-to address"},
                    "attachments": {"type": "array", "description": "File attachments: {filename, content, content_type, is_base64}, or {file_id, filename?, content_type?} for a file a step of this run generated (read from the run's own tenant)"},
                    "track_clicks": {"type": "boolean", "description": "SendGrid: false sends links as written (no click-tracking redirect); omitted keeps the account setting. Over SMTP it goes as SendGrid's X-SMTPAPI header, which other relays ignore"},
                    "track_opens": {"type": "boolean", "description": "SendGrid: false adds no open-tracking pixel; omitted keeps the account setting. Over SMTP it goes as SendGrid's X-SMTPAPI header, which other relays ignore"},
                    "list_unsubscribe": {"type": "string", "description": "An https unsubscribe link: adds the List-Unsubscribe and List-Unsubscribe-Post (one-click, RFC 8058) headers. Anything but a plain https URL refuses the send"}
                },
                required_parameters=["to", "subject", "body"],
                async_supported=True,
                estimated_duration_seconds=1.0
            ),
            AdapterCapability(
                name="send_template_email",
                description="Send an email using a template",
                category="messaging",
                parameters={
                    "to": {"type": "string|array", "description": "Recipient email address(es)"},
                    "subject": {"type": "string", "description": "Email subject"},
                    "template_name": {"type": "string", "description": "Template name"},
                    "template_data": {"type": "object", "description": "Template variables"},
                    "cc": {"type": "string|array", "description": "CC recipients"},
                    "bcc": {"type": "string|array", "description": "BCC recipients"}
                },
                required_parameters=["to", "subject", "template_name"],
                async_supported=True,
                estimated_duration_seconds=1.0
            ),
            AdapterCapability(
                name="send_bulk_email",
                description="Send emails to multiple recipients",
                category="messaging",
                parameters={
                    "recipients": {"type": "array", "description": "Array of recipient objects"},
                    "subject": {"type": "string", "description": "Email subject"},
                    "body": {"type": "string", "description": "Email body template"},
                    "personalization": {"type": "boolean", "description": "Enable personalization", "default": True},
                    "batch_size": {"type": "integer", "description": "Emails per batch", "default": 50}
                },
                required_parameters=["recipients", "subject", "body"],
                async_supported=True,
                estimated_duration_seconds=10.0,
                rate_limit=100  # per minute
            )
        ]
    
    async def execute(self, request: AdapterRequest) -> AdapterResponse:
        """Execute a request to send email."""
        # Validate request
        self.validate_request(request)
        
        # Route to appropriate handler
        if request.capability == "send_email":
            return await self._handle_send_email(request)
        elif request.capability == "send_template_email":
            return await self._handle_send_template_email(request)
        elif request.capability == "send_bulk_email":
            return await self._handle_send_bulk_email(request)
        else:
            raise ValueError(f"Unknown capability: {request.capability}")
    
    @staticmethod
    def _unsubscribe_headers(params: Dict[str, Any]) -> Dict[str, str]:
        """The List-Unsubscribe headers for ``list_unsubscribe``, or {} when it is absent. A value that is not
        a plain https URL raises ValueError, so a header can never be injected."""
        url = params.get("list_unsubscribe")
        if url is None or url == "":
            return {}
        if (not isinstance(url, str) or not url.startswith("https://") or len(url) > 2000
                or any(c in url for c in "<>,\r\n \t") or any(ord(c) < 32 or ord(c) == 127 for c in url)):
            raise ValueError("list_unsubscribe must be a plain https URL")
        return {"List-Unsubscribe": f"<{url}>", "List-Unsubscribe-Post": "List-Unsubscribe=One-Click"}

    def _bad_request(self, request: AdapterRequest, error: str) -> AdapterResponse:
        return AdapterResponse(request_id=request.id, capability=request.capability, status="error",
                               error=error, duration_ms=0)

    @staticmethod
    def _tracking_settings(params: Dict[str, Any]) -> Dict[str, Any]:
        """SendGrid ``tracking_settings`` for an explicit ``track_clicks`` / ``track_opens`` (a real bool
        only; anything else leaves the account's own setting in force)."""
        out: Dict[str, Any] = {}
        if isinstance(params.get("track_clicks"), bool):
            out["click_tracking"] = {"enable": params["track_clicks"], "enable_text": params["track_clicks"]}
        if isinstance(params.get("track_opens"), bool):
            out["open_tracking"] = {"enable": params["track_opens"]}
        return out

    @staticmethod
    def _smtpapi_header(params: Dict[str, Any]) -> Optional[str]:
        """The same choice for a message sent through SendGrid's SMTP relay, where the API's
        tracking_settings don't exist: SendGrid's X-SMTPAPI header with the clicktrack and opentrack
        filters (other relays ignore it). None when neither flag is a real bool."""
        filters: Dict[str, Any] = {}
        if isinstance(params.get("track_clicks"), bool):
            filters["clicktrack"] = {"settings": {"enable": int(params["track_clicks"]),
                                                  "enable_text": params["track_clicks"]}}
        if isinstance(params.get("track_opens"), bool):
            filters["opentrack"] = {"settings": {"enable": int(params["track_opens"])}}
        return json.dumps({"filters": filters}) if filters else None

    async def _send_via_sendgrid(self, request: AdapterRequest) -> AdapterResponse:
        start_time = datetime.utcnow()
        params = request.parameters
        try:
            to_addresses = self._normalize_addresses(params["to"])
            personalization: Dict[str, Any] = {"to": [{"email": a} for a in to_addresses]}
            if cc := self._normalize_addresses(params.get("cc", [])):
                personalization["cc"] = [{"email": a} for a in cc]
            if bcc := self._normalize_addresses(params.get("bcc", [])):
                personalization["bcc"] = [{"email": a} for a in bcc]
            sender: Dict[str, Any] = {"email": params.get("from_email", self.default_from_email)}
            if from_name := params.get("from_name", self.default_from_name):
                sender["name"] = from_name
            content = [{"type": "text/plain", "value": params["body"]}]
            if params.get("body_html"):
                content.append({"type": "text/html", "value": params["body_html"]})
            payload: Dict[str, Any] = {
                "personalizations": [personalization],
                "from": sender,
                "subject": params["subject"],
                "content": content,
            }
            if reply_to := params.get("reply_to"):
                payload["reply_to"] = {"email": reply_to}
            if tracking := self._tracking_settings(params):
                payload["tracking_settings"] = tracking
            if unsubscribe := self._unsubscribe_headers(params):
                payload["headers"] = unsubscribe
            files = await self._resolve_attachments(params.get("attachments") or [],
                                                    (request.context or {}).get("tenant_id"))
            if files:
                payload["attachments"] = [
                    {"content": base64.b64encode(data).decode("ascii"), "filename": name,
                     "type": ctype, "disposition": "attachment"}
                    for name, ctype, data in files]
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    "https://api.sendgrid.com/v3/mail/send",
                    headers={"Authorization": f"Bearer {self.sendgrid_api_key}"},
                    json=payload,
                )
            duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
            if not 200 <= resp.status_code < 300:
                logger.error(f"SendGrid rejected email: {resp.status_code}")
                return AdapterResponse(
                    request_id=request.id,
                    capability=request.capability,
                    status="error",
                    error=f"SendGrid returned HTTP {resp.status_code}: {resp.text[:200]}",
                    duration_ms=duration_ms,
                )
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="success",
                data={"sent": True, "recipients": to_addresses + cc + bcc,
                      "message_id": resp.headers.get("x-message-id")},
                duration_ms=duration_ms,
            )
        except Exception as e:
            logger.error(f"Failed to send email via SendGrid: {type(e).__name__}")
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="error",
                error=str(e) or type(e).__name__,
                duration_ms=(datetime.utcnow() - start_time).total_seconds() * 1000,
            )

    async def _handle_send_email(self, request: AdapterRequest) -> AdapterResponse:
        """Handle sending a single email."""
        try:
            unsubscribe_headers = self._unsubscribe_headers(request.parameters)
        except ValueError as e:
            return self._bad_request(request, str(e))
        if self.provider == "sendgrid":
            return await self._send_via_sendgrid(request)
        start_time = datetime.utcnow()
        
        try:
            # Prepare recipients
            to_addresses = self._normalize_addresses(request.parameters["to"])
            cc_addresses = self._normalize_addresses(request.parameters.get("cc", []))
            bcc_addresses = self._normalize_addresses(request.parameters.get("bcc", []))
            
            # Create message: text and HTML as alternatives, inside a mixed part when files are attached
            attachments = request.parameters.get("attachments") or []
            body = MIMEMultipart("alternative")
            msg = MIMEMultipart("mixed") if attachments else body
            msg["Subject"] = request.parameters["subject"]
            msg["From"] = self._format_address(
                request.parameters.get("from_email", self.default_from_email),
                request.parameters.get("from_name", self.default_from_name)
            )
            msg["To"] = ", ".join(to_addresses)
            
            if cc_addresses:
                msg["Cc"] = ", ".join(cc_addresses)
            
            if reply_to := request.parameters.get("reply_to"):
                msg["Reply-To"] = reply_to

            if smtpapi := self._smtpapi_header(request.parameters):
                msg["X-SMTPAPI"] = smtpapi
            for name, value in unsubscribe_headers.items():
                msg[name] = value
            
            # Add body
            body_text = request.parameters["body"]
            body_html = request.parameters.get("body_html", body_text)
            
            # Add text part
            body.attach(MIMEText(body_text, "plain"))
            
            # Add HTML part if different from text
            if body_html != body_text:
                body.attach(MIMEText(body_html, "html"))
            
            # Add attachments
            if attachments:
                msg.attach(body)
                files = await self._resolve_attachments(attachments, (request.context or {}).get("tenant_id"))
                for name, ctype, data in files:
                    part = MIMEBase(*ctype.split("/", 1))
                    part.set_payload(data)
                    encoders.encode_base64(part)
                    # A header parameter, encoded by the library: a quote or newline can't break out.
                    part.add_header("Content-Disposition", "attachment", filename=name)
                    msg.attach(part)
            
            # Send email
            all_recipients = to_addresses + cc_addresses + bcc_addresses
            
            async with await self._smtp_client() as smtp:
                await smtp.login(self.smtp_username, self.smtp_password)
                await smtp.send_message(msg, recipients=all_recipients)
            
            duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            # Publish email sent event
            await event_bus.publish(
                "adapter.email.sent",
                {
                    "to": to_addresses,
                    "subject": request.parameters["subject"],
                    "recipients_count": len(all_recipients)
                },
                source_id=self.id,
                source_type="adapter"
            )
            
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="success",
                data={
                    "sent": True,
                    "recipients": all_recipients,
                    "message_id": msg.get("Message-ID")
                },
                duration_ms=duration_ms
            )
            
        except Exception as e:
            logger.error(f"Failed to send email: {type(e).__name__}")
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="error",
                error=str(e),
                duration_ms=(datetime.utcnow() - start_time).total_seconds() * 1000
            )
    
    async def _handle_send_template_email(self, request: AdapterRequest) -> AdapterResponse:
        """Handle sending a template email."""
        # Get template
        template_name = request.parameters["template_name"]
        template_data = request.parameters.get("template_data", {})
        
        # Load template (in a real implementation, this would load from a template engine)
        templates = {
            "welcome": {
                "body": "Welcome {{name}}! Thank you for joining {{company}}.",
                "body_html": "<h1>Welcome {{name}}!</h1><p>Thank you for joining {{company}}.</p>"
            },
            "notification": {
                "body": "Hi {{name}}, {{message}}",
                "body_html": "<p>Hi {{name}},</p><p>{{message}}</p>"
            }
        }
        
        template = templates.get(template_name)
        if not template:
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="error",
                error=f"Template '{template_name}' not found"
            )
        
        # Render template
        body = self._render_template(template["body"], template_data)
        body_html = self._render_template(template.get("body_html", body), template_data)
        
        # Send email with rendered content
        email_request = AdapterRequest(
            capability="send_email",
            parameters={
                **request.parameters,
                "body": body,
                "body_html": body_html
            }
        )
        
        return await self._handle_send_email(email_request)
    
    async def _handle_send_bulk_email(self, request: AdapterRequest) -> AdapterResponse:
        """Handle sending bulk emails."""
        start_time = datetime.utcnow()
        
        try:
            recipients = request.parameters["recipients"]
            subject = request.parameters["subject"]
            body_template = request.parameters["body"]
            personalization = request.parameters.get("personalization", True)
            batch_size = request.parameters.get("batch_size", 50)
            
            sent_count = 0
            failed_count = 0
            errors = []
            
            # Process in batches
            for i in range(0, len(recipients), batch_size):
                batch = recipients[i:i + batch_size]
                
                # Send emails in parallel within batch
                tasks = []
                for recipient in batch:
                    if personalization:
                        # Personalize content
                        personalized_body = self._render_template(body_template, recipient)
                        personalized_subject = self._render_template(subject, recipient)
                    else:
                        personalized_body = body_template
                        personalized_subject = subject
                    
                    email_request = AdapterRequest(
                        capability="send_email",
                        parameters={
                            "to": recipient.get("email", recipient),
                            "subject": personalized_subject,
                            "body": personalized_body
                        }
                    )
                    
                    task = asyncio.create_task(self._handle_send_email(email_request))
                    tasks.append(task)
                
                # Wait for batch to complete
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                for result in results:
                    if isinstance(result, AdapterResponse) and result.status == "success":
                        sent_count += 1
                    else:
                        failed_count += 1
                        if isinstance(result, AdapterResponse):
                            errors.append(result.error)
                
                # Rate limiting between batches
                if i + batch_size < len(recipients):
                    await asyncio.sleep(1)  # 1 second between batches
            
            duration_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="success" if failed_count == 0 else "partial",
                data={
                    "sent_count": sent_count,
                    "failed_count": failed_count,
                    "total_recipients": len(recipients),
                    "errors": errors[:10]  # First 10 errors
                },
                duration_ms=duration_ms
            )
            
        except Exception as e:
            return AdapterResponse(
                request_id=request.id,
                capability=request.capability,
                status="error",
                error=str(e),
                duration_ms=(datetime.utcnow() - start_time).total_seconds() * 1000
            )
    
    def _normalize_addresses(self, addresses: Any) -> List[str]:
        """Normalize email addresses to a list."""
        if not addresses:
            return []
        if isinstance(addresses, str):
            return [addr.strip() for addr in addresses.split(",")]
        if isinstance(addresses, list):
            return addresses
        return [str(addresses)]
    
    def _format_address(self, email: str, name: Optional[str] = None) -> str:
        """Format email address with optional name."""
        if name:
            return f'"{name}" <{email}>'
        return email
    
    def _render_template(self, template: str, data: Dict[str, Any]) -> str:
        """Simple template rendering (replace with Jinja2 in production)."""
        result = template
        for key, value in data.items():
            result = result.replace(f"{{{{{key}}}}}", str(value))
        return result
    
    async def _resolve_attachments(self, attachments: List[Dict[str, Any]],
                                   tenant_id: Optional[str]) -> List[tuple]:
        """``(filename, content_type, bytes)`` for each attachment: inline content, or a file a step
        of this run staged, named by ``file_id`` and read from the run's own tenant folder (never a
        path the caller gives). A reference that can't be honoured fails the send."""
        files = []
        for attachment in attachments:
            if not isinstance(attachment, dict):
                continue
            name = str(attachment.get("filename") or "attachment").replace("\r", " ").replace("\n", " ")
            ctype = str(attachment.get("content_type") or "application/octet-stream")
            if "/" not in ctype:
                ctype = "application/octet-stream"
            if attachment.get("file_id"):
                try:
                    data = await asyncio.to_thread(read_staged_file, tenant_id, str(attachment["file_id"]))
                except StagedFileRefused as refused:
                    raise ValueError(f"attachment refused: {refused}") from None
            else:
                content = attachment.get("content")
                if not content:
                    continue
                if attachment.get("is_base64", False):
                    data = base64.b64decode(content)
                else:
                    data = content.encode() if isinstance(content, str) else content
            files.append((name, ctype, data))
        return files

    async def _perform_health_check(self) -> Dict[str, Any]:
        """Perform email adapter health check."""
        try:
            async with await self._smtp_client(timeout=5) as smtp:
                await smtp.login(self.smtp_username, self.smtp_password)
            
            return {
                "status": "healthy",
                "smtp_host": self.smtp_host,
                "smtp_port": self.smtp_port
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e)
            }