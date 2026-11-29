"""Verify a Google-signed OIDC token, as Cloud Tasks and Cloud Scheduler send them."""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def verify_google_oidc(authorization: Optional[str], audience: Optional[str],
                       service_account: Optional[str]) -> bool:
    """True when ``authorization`` is a bearer token Google signed for ``audience`` and the
    verified email ``service_account``. Refuses when either expected value is unset."""
    if not audience or not service_account:
        return False
    if not authorization or not authorization.lower().startswith("bearer "):
        return False
    try:
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token
    except ImportError:  # google-auth ships with the Enterprise (Cloud Run) image only
        logger.error("google-auth is not installed; refusing an OIDC-authenticated callback")
        return False
    try:
        claims = id_token.verify_oauth2_token(
            authorization.split(" ", 1)[1], google_requests.Request(), audience=audience)
    except Exception as exc:
        logger.warning("Rejected an OIDC-authenticated callback: %s", exc)
        return False
    return claims.get("email") == service_account and bool(claims.get("email_verified"))
