"""Every HTTP response the API sends carries the security headers; streams and websockets still work.

api.enterprise.aictrlnet.com sent none on 3 Dec 2026 (middleware/security_headers.py). The middleware is
outermost, so error and CORS responses carry them too, and it is plain ASGI, so an SSE stream arrives
chunk by chunk and a websocket handshake is untouched.
"""
import asyncio

from fastapi import WebSocket
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from core.app import create_app
from middleware.security_headers import API_SECURITY_HEADERS, SecurityHeadersMiddleware

ORIGIN = "http://localhost:3000"
EXPECTED = {name.decode(): value.decode() for name, value in API_SECURITY_HEADERS}


def _assert_headers(resp):
    for name, value in EXPECTED.items():
        assert resp.headers.get(name) == value, (name, resp.headers.get(name))
    # HSTS is off unless API_HSTS_MAX_AGE turns it on (hosted does; the test stack doesn't).
    assert "strict-transport-security" not in resp.headers


def _app():
    app = create_app()

    async def json_route():
        return {"ok": True}

    async def own_csp():
        return JSONResponse({"ok": True}, headers={"Content-Security-Policy": "default-src 'none'"})

    async def boom():
        raise RuntimeError("boom")

    async def sse():
        async def events():
            for i in range(3):
                yield f"data: {i}\n\n"
                await asyncio.sleep(0)
        return StreamingResponse(events(), media_type="text/event-stream")

    async def echo(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_text(await websocket.receive_text())
        await websocket.close()

    app.add_api_route("/__test__/json", json_route)
    app.add_api_route("/__test__/own-csp", own_csp)
    app.add_api_route("/__test__/boom", boom)
    app.add_api_route("/__test__/sse", sse)
    app.add_api_websocket_route("/__test__/ws", echo)
    return app


def test_the_middleware_is_outermost_after_the_client_address():
    # Only TrustedProxyMiddleware, which sets the client address and sends nothing, is outside.
    from middleware.trusted_proxy import TrustedProxyMiddleware

    stack = [m.cls for m in create_app().user_middleware]
    assert stack[:2] == [TrustedProxyMiddleware, SecurityHeadersMiddleware]


def test_a_json_response_carries_the_headers():
    resp = TestClient(_app()).get("/__test__/json")
    assert resp.status_code == 200 and resp.json() == {"ok": True}
    _assert_headers(resp)


def test_an_error_and_a_cors_preflight_carry_them_too():
    client = TestClient(_app(), raise_server_exceptions=False)
    error = client.get("/__test__/boom", headers={"Origin": ORIGIN})
    assert error.status_code == 500 and error.headers.get("access-control-allow-origin") == ORIGIN
    _assert_headers(error)
    preflight = client.options("/__test__/json", headers={
        "Origin": ORIGIN, "Access-Control-Request-Method": "GET"})
    assert preflight.status_code == 200
    _assert_headers(preflight)


def test_a_header_the_response_sets_is_kept_and_not_doubled():
    resp = TestClient(_app()).get("/__test__/own-csp")
    assert resp.headers.get_list("content-security-policy") == ["default-src 'none'"]
    assert resp.headers.get("x-frame-options") == EXPECTED["x-frame-options"]


def test_an_sse_stream_arrives_whole_with_the_headers():
    with TestClient(_app()).stream("GET", "/__test__/sse") as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        _assert_headers(resp)
        chunks = [c for c in resp.iter_text() if c]
    assert "".join(chunks) == "data: 0\n\ndata: 1\n\ndata: 2\n\n"


def test_a_websocket_handshake_and_echo_are_untouched():
    with TestClient(_app()).websocket_connect("/__test__/ws") as ws:
        ws.send_text("ping")
        assert ws.receive_text() == "ping"


def _bare(hsts_max_age):
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse as Plain
    from starlette.routing import Route

    async def ok(request):
        return Plain({"ok": True})
    app = Starlette(routes=[Route("/", ok)])
    app.add_middleware(SecurityHeadersMiddleware, hsts_max_age=hsts_max_age)
    return TestClient(app)


def test_hsts_is_off_at_zero_and_a_year_with_subdomains_when_set():
    off = _bare(0).get("/")
    assert "strict-transport-security" not in off.headers
    assert off.headers.get("x-content-type-options") == "nosniff"
    on = _bare(31536000).get("/")
    assert on.headers.get("strict-transport-security") == "max-age=31536000; includeSubDomains"
    assert on.headers.get("x-frame-options") == "DENY"


def test_hsts_follows_the_setting(monkeypatch):
    # get_settings() builds Settings from the environment on every call.
    monkeypatch.setenv("API_HSTS_MAX_AGE", "600")
    assert _bare(None).get("/").headers.get("strict-transport-security") == "max-age=600; includeSubDomains"
