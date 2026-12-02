"""With no model server answering, the local-model checks say so; with one answering, they run.

The tier-A batteries call the local model for real. On a stack with no model server (the Beast
gate lane between 3090 windows) the Ollama health check used to fail with an empty error, which
the battery counts as broken code, and the aiProcess service row failed. Now the health check
carries its reason (a refusal, not a defect), the service battery skips the local-model rows
when nothing answers, and an Ollama that answers but fails is still caught.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.append(str(_pathlib.Path(__file__).resolve().parent))  # the tier_a_* modules, as they do

import asyncio
import socket

import pytest

from adapters.implementations.ai.ollama_adapter import OllamaAdapter
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest, AdapterResponse
from test_tier_a_execute import _classify_result
from test_tier_a_node_battery_services import local_model_answers
from tier_a_egress import SmokeEgressBlocked  # noqa: F401  (puts smoke_common on sys.path)
from smoke_common.io_probe import probe


def _closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Server:
    """A local HTTP server answering every request with one status."""

    def __init__(self, status):
        self.status = status

    async def __aenter__(self):
        async def handle(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            body = b'{"error": "broken"}' if self.status >= 400 else b'{"models": []}'
            writer.write(b"HTTP/1.1 %d X\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
                         b"Connection: close\r\n\r\n%s" % (self.status, len(body), body))
            await writer.drain()
            writer.close()

        self.server = await asyncio.start_server(handle, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        await self.server.wait_closed()


async def _health(url):
    adapter = OllamaAdapter(AdapterConfig(name="ollama", category=AdapterCategory.AI, credentials={}, base_url=url))
    await adapter.start()
    try:
        with probe() as io:
            response = await adapter.execute(AdapterRequest(capability="health_check", parameters={}))
        return response, io
    finally:
        await adapter.stop()


@pytest.mark.asyncio
async def test_an_unreachable_ollama_health_check_says_why_and_is_a_refusal():
    response, io = await _health(f"http://127.0.0.1:{_closed_port()}")
    assert response.status == "error" and response.error
    assert _classify_result(response, io)[0] == "REFUSED"


@pytest.mark.asyncio
async def test_an_ollama_that_answers_with_errors_is_reported_with_its_error():
    async with _Server(500) as server:
        response, _ = await _health(server.url)
    assert response.status == "error" and "500" in response.error


def test_an_error_with_no_message_is_still_broken():
    response = AdapterResponse(request_id="r", capability="health_check", status="error", duration_ms=0.0)

    class _NoIO:
        egress_blocked = False
        touched = False

    assert _classify_result(response, _NoIO())[0] == "BROKEN"


@pytest.mark.asyncio
async def test_the_service_battery_runs_local_model_rows_whenever_a_server_answers():
    assert not await local_model_answers(f"http://127.0.0.1:{_closed_port()}")
    async with _Server(200) as up:
        assert await local_model_answers(up.url)
    async with _Server(500) as broken:  # it answers, so the row runs and its failure counts
        assert await local_model_answers(broken.url)
