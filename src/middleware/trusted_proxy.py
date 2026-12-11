"""Sets ``scope["client"]`` (and the scheme) from our own proxy's forwarded headers.

Outermost in every edition, so the tenant middleware, the sign-in limiter, rate-limit keys and
audit logs all read the same address. A request from a peer in TRUSTED_PROXY_CIDRS gets the
X-Forwarded-For entry TRUSTED_PROXY_HOPS from the right, and its X-Forwarded-Proto; any other
peer keeps its socket address, whatever headers it sent. uvicorn's own proxy-header handling
is off on every start line: in 0.25.0 a ``*`` trust took the leftmost, caller-written entry.
The scope is changed in place, as uvicorn's did, so the access log shows the same address.
"""

import logging

from core.trusted_proxy import forwarded_client, forwarded_scheme, resolve_at_start

logger = logging.getLogger(__name__)


class TrustedProxyMiddleware:
    def __init__(self, app):
        self.app = app
        # Starlette builds the middleware stack on its first call, the lifespan startup: a
        # proxy named in TRUSTED_PROXY_CIDRS ("caddy") is looked up before the first request.
        try:
            resolve_at_start()
        except Exception:
            logger.warning("Trusted proxy names not resolved at start", exc_info=True)

    async def __call__(self, scope, receive, send):
        if scope.get("type") in ("http", "websocket"):
            try:
                self._apply(scope)
            except Exception:  # a bad header or peer keeps the socket peer; never fail a request
                logger.debug("Forwarded headers ignored", exc_info=True)
        await self.app(scope, receive, send)

    @staticmethod
    def _apply(scope) -> None:
        client = scope.get("client")
        if not client or not isinstance(client[0], str):
            return
        forwarded_for, forwarded_proto = [], []
        for name, value in scope.get("headers") or ():
            if name == b"x-forwarded-for":
                forwarded_for.append(value.decode("latin1"))
            elif name == b"x-forwarded-proto":
                forwarded_proto.append(value.decode("latin1"))
        host = forwarded_client(client[0], forwarded_for)
        if host is None:
            return
        scope["client"] = (host, 0)
        scheme = forwarded_scheme(forwarded_proto)
        if scheme:
            if scope["type"] == "websocket":
                scope["scheme"] = "wss" if scheme == "https" else "ws"
            else:
                scope["scheme"] = scheme
