"""Cloudflare Turnstile verification for anonymous web forms (G105).

``verify_turnstile`` asks Cloudflare's siteverify endpoint whether a widget
token is genuine. It fails closed: a deploy environment without
``TURNSTILE_SECRET_KEY``, a network error, a timeout, a non-200 reply or an
unreadable body all count as not verified. Only outside a deploy environment,
with no secret set, is the check skipped (local development).

Replay protection is Cloudflare's: siteverify rejects a token it has already
seen, so nothing is cached here.
"""

import logging
import os
from typing import Optional, Set
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
_TIMEOUT_SECONDS = 5.0
_MAX_TOKEN_CHARS = 2048
# Same set as channel_webhook._DEPLOY_ENVIRONMENTS.
_DEPLOY_ENVIRONMENTS = {"production", "prod", "staging", "stage"}


def is_deploy_env() -> bool:
    from core.config import get_settings

    return (getattr(get_settings(), "ENVIRONMENT", "") or "").strip().lower() in _DEPLOY_ENVIRONMENTS


def allowed_hostnames() -> Optional[Set[str]]:
    """Hosts of PUBLIC_ENTRY_ALLOWED_ORIGINS; None when the variable is unset."""
    raw = os.getenv("PUBLIC_ENTRY_ALLOWED_ORIGINS", "")
    if not raw.strip():
        return None
    hosts = set()
    for origin in raw.split(","):
        host = urlparse(origin.strip()).hostname
        if host:
            hosts.add(host.lower())
    return hosts


async def verify_turnstile(token: str, remote_ip: str, expected_action: Optional[str] = None) -> bool:
    """True only for a token Cloudflare accepts, solved on one of our own pages: the
    siteverify ``hostname`` must be a host of PUBLIC_ENTRY_ALLOWED_ORIGINS (a deploy
    environment without that variable refuses every token), and with ``expected_action``
    its ``action`` must be that widget action (a token solved on another form is refused)."""
    secret = os.getenv("TURNSTILE_SECRET_KEY", "")
    if not secret:
        if is_deploy_env():
            logger.error("TURNSTILE_SECRET_KEY is not set in a deploy environment; refusing the submission")
            return False
        logger.warning("TURNSTILE_SECRET_KEY is not set; captcha check skipped outside a deploy environment")
        return True
    if not token or not isinstance(token, str) or len(token) > _MAX_TOKEN_CHARS:
        return False
    data = {"secret": secret, "response": token}
    if remote_ip and remote_ip != "unknown":
        data["remoteip"] = remote_ip
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            resp = await client.post(SITEVERIFY_URL, data=data)
        if resp.status_code != 200:
            logger.warning("Turnstile siteverify answered %s; not verified", resp.status_code)
            return False
        body = resp.json()
    except Exception as e:
        logger.warning("Turnstile siteverify failed (%s); not verified", type(e).__name__)
        return False
    if not isinstance(body, dict) or body.get("success") is not True:
        codes = body.get("error-codes") if isinstance(body, dict) else None
        logger.info("Turnstile token rejected: %s", codes)
        return False
    hosts = allowed_hostnames()
    if hosts is None:
        if is_deploy_env():
            logger.error("PUBLIC_ENTRY_ALLOWED_ORIGINS is not set in a deploy environment; refusing the token")
            return False
        return True
    hostname = body.get("hostname")
    if not isinstance(hostname, str) or hostname.lower() not in hosts:
        logger.warning("Turnstile token solved on %r, not on an allowed host; not verified", hostname)
        return False
    if expected_action is not None and body.get("action") != expected_action:
        logger.warning("Turnstile token solved for another action; not verified")
        return False
    return True
