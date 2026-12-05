"""A workflow execution's live updates go to its own tenant only.

``/ws/workflows/{execution_id}`` authenticated the caller and then joined any execution id it was
given: a signed-in user of one tenant who had another tenant's execution id received that run's
events (workflow id, status, trigger metadata, error text). Found by the unauthenticated-route
audit of 5 Dec 2026 (RLS sweep 5 follow-up); no Trello card.

Pins that the socket joins only an execution of the caller's tenant, and is closed with 4403
before it joins anything otherwise.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import WebSocketDisconnect

from api.v1.websocket import workflow_ws

EXECUTION = "6f1d2c3b-4a5e-4f60-9a1b-2c3d4e5f6a7b"


class FakeSocket:
    def __init__(self):
        self.closed = None
        self.sent = []

    async def accept(self):
        return None

    async def close(self, code=1000, reason=None):
        self.closed = code

    async def send_json(self, message):
        self.sent.append(message)

    async def receive_text(self):
        raise WebSocketDisconnect()


def _db(execution_tenant):
    """A session whose execution lookup finds a row of ``execution_tenant``, or none."""
    result = MagicMock()
    result.scalar_one_or_none.return_value = execution_tenant
    db = MagicMock()
    db.execute = AsyncMock(return_value=result)
    return db


@pytest.fixture
def manager(monkeypatch):
    fresh = workflow_ws.WorkflowConnectionManager()
    monkeypatch.setattr(workflow_ws, "manager", fresh)
    return fresh


def _signed_in(monkeypatch, tenant):
    monkeypatch.setattr(workflow_ws, "verify_token", AsyncMock(return_value={
        "id": "user-x", "email": "x@tenant-x.example.com", "tenant_id": tenant}))


@pytest.mark.asyncio
async def test_a_user_cannot_watch_another_tenants_execution(monkeypatch, manager):
    _signed_in(monkeypatch, "tenant-x")
    socket = FakeSocket()

    await workflow_ws.workflow_execution_websocket(socket, EXECUTION, token="jwt", db=_db("tenant-y"))

    assert socket.closed == 4403
    assert manager.active_connections == {}
    assert socket.sent == []


@pytest.mark.asyncio
async def test_an_execution_the_user_cannot_see_is_refused(monkeypatch, manager):
    _signed_in(monkeypatch, "tenant-x")
    socket = FakeSocket()

    await workflow_ws.workflow_execution_websocket(socket, EXECUTION, token="jwt", db=_db(None))

    assert socket.closed == 4403
    assert manager.active_connections == {}


@pytest.mark.asyncio
async def test_a_malformed_execution_id_is_refused(monkeypatch, manager):
    _signed_in(monkeypatch, "tenant-x")
    socket = FakeSocket()

    await workflow_ws.workflow_execution_websocket(socket, "not-a-uuid", token="jwt", db=_db("tenant-x"))

    assert socket.closed == 4403
    assert manager.active_connections == {}


@pytest.mark.asyncio
async def test_a_user_with_no_tenant_is_refused(monkeypatch, manager):
    _signed_in(monkeypatch, None)
    socket = FakeSocket()

    await workflow_ws.workflow_execution_websocket(socket, EXECUTION, token="jwt", db=_db("default-tenant"))

    assert socket.closed == 4403
    assert manager.active_connections == {}


@pytest.mark.asyncio
async def test_a_user_watches_their_own_tenants_execution(monkeypatch, manager):
    _signed_in(monkeypatch, "tenant-x")
    socket = FakeSocket()

    await workflow_ws.workflow_execution_websocket(socket, EXECUTION, token="jwt", db=_db("tenant-x"))

    assert socket.closed is None
    assert [m["type"] for m in socket.sent] == ["connection"]
