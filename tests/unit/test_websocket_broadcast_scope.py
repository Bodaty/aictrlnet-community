"""A WebSocket broadcast reaches the sender's own tenant only, and only its administrator sends one.

The check used to read ``user["role"]``, which no real sign-in carries, so no one could broadcast,
superusers included. And ``manager.broadcast`` sends to every connection on the service, so
letting a tenant administrator use it would have reached other tenants. Who may broadcast is
decided at connect (``can_broadcast``, ``is_tenant_admin``; covered with real tenants in
editions/enterprise/tests/integration/test_tenant_admin_checks.py). The message goes out with
``send_to_tenant``.
"""

import json

import pytest

from api.v1.endpoints import websocket as ws


class FakeSocket:
    def __init__(self):
        self.sent = []

    async def accept(self):
        return None

    async def send_text(self, text):
        self.sent.append(json.loads(text))


@pytest.fixture
def connections(monkeypatch):
    manager = ws.ConnectionManager()
    monkeypatch.setattr(ws, "manager", manager)
    return manager


async def _connect(manager, user_id, tenant):
    socket = FakeSocket()
    await manager.connect(socket, user_id, {"edition": "enterprise", "tenant_id": tenant})
    return socket


@pytest.mark.asyncio
async def test_an_admins_broadcast_reaches_their_tenant_and_no_other(connections):
    sender = await _connect(connections, "admin-a", "tenant-a")
    colleague = await _connect(connections, "member-a", "tenant-a")
    stranger = await _connect(connections, "member-b", "tenant-b")

    await ws.handle_client_message(sender, {"id": "admin-a", "tenant_id": "tenant-a"},
                                   {"type": "broadcast", "message": "hello"}, may_broadcast=True)

    assert [m["message"] for m in colleague.sent if m["type"] == "broadcast"] == ["hello"]
    assert stranger.sent == [] and sender.sent == []


@pytest.mark.asyncio
async def test_a_disconnect_is_announced_to_the_users_own_tenant_only(connections, monkeypatch):
    """The disconnect notice went to every connection on the service, every tenant's (5 Dec 2026)."""
    from unittest.mock import AsyncMock

    from fastapi import WebSocketDisconnect

    colleague = await _connect(connections, "member-a", "tenant-a")
    stranger = await _connect(connections, "member-b", "tenant-b")

    class LeavingSocket(FakeSocket):
        async def receive_text(self):
            raise WebSocketDisconnect()

    monkeypatch.setattr(ws, "verify_token", AsyncMock(return_value={
        "id": "leaver-a", "username": "leaver", "tenant_id": "tenant-a"}))
    monkeypatch.setattr(ws, "can_broadcast", AsyncMock(return_value=False))

    await ws.websocket_endpoint(LeavingSocket(), token="jwt", edition="enterprise", db=None)

    assert [m["user_id"] for m in colleague.sent if m["type"] == "user_disconnected"] == ["leaver-a"]
    assert stranger.sent == []


@pytest.mark.asyncio
async def test_a_member_cannot_broadcast(connections):
    sender = await _connect(connections, "member-a", "tenant-a")
    colleague = await _connect(connections, "other-a", "tenant-a")

    await ws.handle_client_message(sender, {"id": "member-a", "tenant_id": "tenant-a"},
                                   {"type": "broadcast", "message": "hello"})

    assert colleague.sent == []
    assert [m["type"] for m in sender.sent] == ["error"]
