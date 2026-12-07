"""MCP endpoints answer failures with a fixed message and a reference, never the exception's text.

History (6 Dec 2026, the second tranche of the error-text fix): the MCP endpoints in every edition
answered `HTTPException(500, detail=f"Failed to ...: {str(e)}")`, and a refused server url answered
the outbound check's own words, which name the address the host resolves to. Now the 500s answer
through core.error_refs.failure_answer and a refused url answers a fixed sentence. The repo-wide
guard is tests/integration/regressions/test_api_errors_carry_no_exception_text.py.

Caught by our own review, no Trello card.
"""

import logging
import re

import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.asyncio

SECRET_TEXT = "password=hunter2 host=db-internal.svc"
PRIVATE = "10.0.0.5"


async def test_a_failed_tool_listing_answers_a_reference_not_the_error(monkeypatch, caplog):
    from api.v1.endpoints import mcp_agent

    async def broken():
        raise RuntimeError(SECRET_TEXT)

    monkeypatch.setattr(mcp_agent, "get_tool_provider", broken)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(HTTPException) as caught:
            await mcp_agent.list_agent_available_tools(server=None, refresh=False, db=None, current_user={"id": "u1"})
    assert caught.value.status_code == 500
    match = re.fullmatch(r"Failed to list MCP tools \(ref ([0-9a-f]{12})\)", caught.value.detail)
    assert match, caught.value.detail
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert match.group(1) in logged and "RuntimeError" in logged and SECRET_TEXT not in logged


async def test_a_refused_server_url_does_not_describe_its_resolution(monkeypatch):
    import core.ssrf as ssrf
    from api.v1.endpoints import mcp

    monkeypatch.delenv("OUTBOUND_PRIVATE_HOSTS_ALLOWED", raising=False)
    monkeypatch.setattr(ssrf, "_resolve", lambda host: {PRIVATE})
    with pytest.raises(HTTPException) as caught:
        await mcp._assert_outbound_url_allowed("https://mcp.example.test/sse")
    assert (caught.value.status_code, caught.value.detail) == (400, "url is not an allowed destination")
