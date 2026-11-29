"""Body size cap for the anonymous public entry routes (G105).

Starlette reads and buffers a whole multipart body before a handler can look at
it, so an unauthenticated caller could make every request spool up to the
platform's own limit before the captcha or the image cap ever ran. This guard
answers 413 before the body is read when Content-Length is over the cap, and
counts the bytes of a body without one (chunked), cutting it off with 413 as
soon as it passes the cap.
"""

import json

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from services.public_entry import DEFAULT_MAX_IMAGE_BYTES, DEFAULT_MAX_TEXT_CHARS

PUBLIC_PREFIX = "/api/v1/public/"
# The largest image, the longest text at 4 bytes a character, and 64 KB for the
# other fields and the multipart framing.
MAX_PUBLIC_BODY_BYTES = DEFAULT_MAX_IMAGE_BYTES + DEFAULT_MAX_TEXT_CHARS * 4 + 64 * 1024

_TOO_LARGE = json.dumps({"error": "too_large", "limit": MAX_PUBLIC_BODY_BYTES}).encode()


async def _send_413(send: Send, body: bytes) -> None:
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                            (b"connection", b"close")]})
    await send({"type": "http.response.body", "body": body})


class PublicBodyLimitMiddleware:
    def __init__(self, app: ASGIApp, limit: int = MAX_PUBLIC_BODY_BYTES):
        self.app = app
        self.limit = limit
        self.body = (_TOO_LARGE if limit == MAX_PUBLIC_BODY_BYTES
                     else json.dumps({"error": "too_large", "limit": limit}).encode())

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope.get("path", "").startswith(PUBLIC_PREFIX):
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers") or []:
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = self.limit + 1
                if declared > self.limit:
                    await _send_413(send, self.body)
                    return

        state = {"received": 0, "blocked": False, "started": False}

        async def guarded_send(message: Message) -> None:
            if state["blocked"]:
                return  # the 413 already went out; drop whatever the app says after the cut
            if message["type"] == "http.response.start":
                state["started"] = True
            await send(message)

        async def limited_receive() -> Message:
            if state["blocked"]:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                state["received"] += len(message.get("body", b""))
                if state["received"] > self.limit:
                    if not state["started"]:
                        await _send_413(send, self.body)
                    state["blocked"] = True
                    return {"type": "http.disconnect"}
            return message

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if state["blocked"]:
                return  # the app failed because the body was cut off; the 413 is the answer
            raise
