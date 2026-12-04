"""Security headers on every HTTP response the API sends.

On 3 Dec 2026 api.enterprise.aictrlnet.com answered with none: no Strict-Transport-Security,
X-Content-Type-Options, X-Frame-Options or Referrer-Policy (services.security_basic defined them, and
nothing applied them). This adds them to every HTTP response, error and CORS responses included, as
the outermost middleware.

A plain ASGI middleware on purpose. It changes only the `http.response.start` message, so a streamed
body (SSE, a file) passes through as the app sends it; BaseHTTPMiddleware would buffer and re-wrap it.
WebSocket scopes pass through untouched. A header a response already sets is kept, never doubled.

The API serves JSON and no HTML page anything frames, so framing is denied outright; the CSP is only
`frame-ancestors 'none'`, which leaves the docs page's scripts alone.

Strict-Transport-Security is a setting, API_HSTS_MAX_AGE (seconds, with includeSubDomains; 0 sends
none, the default). Hosted turns it on at a year. A self-hosted install leaves it off: behind a
private or fallback certificate, a year of HSTS turns any certificate problem into a lockout of the
clinic's PCs with no click-through.
"""

API_SECURITY_HEADERS = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"strict-origin-when-cross-origin"),
    (b"content-security-policy", b"frame-ancestors 'none'"),
)


def hsts_header(max_age: int):
    """The HSTS header for `max_age` seconds, or None when it is 0 (off)."""
    if max_age <= 0:
        return None
    return (b"strict-transport-security", f"max-age={max_age}; includeSubDomains".encode())


class SecurityHeadersMiddleware:
    def __init__(self, app, hsts_max_age=None):
        self.app = app
        if hsts_max_age is None:
            from core.config import get_settings
            hsts_max_age = get_settings().API_HSTS_MAX_AGE
        hsts = hsts_header(int(hsts_max_age))
        self.headers = API_SECURITY_HEADERS + ((hsts,) if hsts else ())

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                headers.extend((name, value) for name, value in self.headers if name not in present)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
