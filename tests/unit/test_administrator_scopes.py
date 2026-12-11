"""core.administrator_scopes: which scopes a holder keeps (fix-queue row of 1 Dec 2026)."""

import logging

import pytest

import core.administrator_scopes as admin_scopes


@pytest.fixture
def administers(monkeypatch):
    calls = []

    def set_to(answer):
        async def fake(db, holder, tenant_id):
            calls.append(tenant_id)
            return answer
        monkeypatch.setattr(admin_scopes, "is_tenant_admin", fake)
        return calls
    return set_to


def test_the_administrator_scopes_are_write_roles_and_write_credentials():
    from mcp_server.scopes import ADMINISTRATOR_SCOPES, ALL_SCOPES

    assert ADMINISTRATOR_SCOPES == {"write:roles", "write:credentials"}
    assert ADMINISTRATOR_SCOPES <= ALL_SCOPES


@pytest.mark.asyncio
async def test_a_non_administrator_keeps_everything_else_in_order(administers):
    calls = administers(False)
    kept, withheld = await admin_scopes.scopes_for_holder(
        None, {"id": "u"}, "t-a", ["read:usage", "write:roles", "read:mfa", "write:credentials"])
    assert kept == ["read:usage", "read:mfa"]
    assert withheld == ["write:credentials", "write:roles"]
    assert calls == ["t-a"]


@pytest.mark.asyncio
async def test_the_tenants_administrator_keeps_them(administers):
    administers(True)
    scopes = ["write:roles", "read:usage"]
    assert await admin_scopes.scopes_for_holder(None, {"id": "u"}, "t-a", scopes) == (scopes, [])


@pytest.mark.asyncio
async def test_no_administrator_scope_asks_nobody(administers):
    calls = administers(False)
    assert await admin_scopes.scopes_for_holder(None, {"id": "u"}, "t-a", ["read:usage"]) == (["read:usage"], [])
    assert calls == []


def test_the_audit_line_names_the_holder_the_scopes_and_the_reason(caplog):
    with caplog.at_level(logging.WARNING, logger="aictrlnet.audit.scopes"):
        admin_scopes.record_withheld({"id": "u-1"}, "t-a", ["write:roles"], "oauth_consent")
    line = caplog.records[-1].getMessage()
    assert "user=u-1" in line and "tenant=t-a" in line and "scopes=write:roles" in line
    assert "at=oauth_consent" in line and "not the tenant's administrator" in line
