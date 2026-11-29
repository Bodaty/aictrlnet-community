"""CORS for the public entry routes only (G105).

The public page (e.g. https://hitlai.net/ask) is on another origin and must be
able to call ``/api/v1/public/*``, but must not gain the credentialed CORS the
app's own origins have on the rest of the API. This wraps the app outermost:
requests under the public prefix get their own CORS policy (the origins in
``PUBLIC_ENTRY_ALLOWED_ORIGINS``, no credentials, GET/POST only); every other
request goes straight through to the app's usual CORS.
"""

import os
from typing import List

from starlette.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

PUBLIC_PREFIX = "/api/v1/public/"


def public_entry_origins() -> List[str]:
    raw = os.getenv("PUBLIC_ENTRY_ALLOWED_ORIGINS", "")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip() and o.strip() != "*"]


class PublicEntryCORSMiddleware:
    def __init__(self, app: ASGIApp, origins: List[str]):
        self.app = app
        self.public = CORSMiddleware(
            app,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            max_age=600,
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path", "").startswith(PUBLIC_PREFIX):
            await self.public(scope, receive, send)
            return
        await self.app(scope, receive, send)


def add_public_entry_middleware(app) -> None:
    """The public routes' body cap, and their CORS when origins are configured.
    Call after the app's own CORSMiddleware so both wrap outermost (the CORS one
    outside the cap, so a 413 still carries CORS headers)."""
    from middleware.public_body_limit import PublicBodyLimitMiddleware

    app.add_middleware(PublicBodyLimitMiddleware)
    origins = public_entry_origins()
    if origins:
        app.add_middleware(PublicEntryCORSMiddleware, origins=origins)
