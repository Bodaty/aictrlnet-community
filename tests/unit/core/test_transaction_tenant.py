"""Which tenant a transaction runs as: the session's binding, else the task's tenant context.

A session opened inside tenant B's run (no binding of its own) used to run on the
connect-time default, default-tenant: under forced RLS it saw none of B's rows,
and default-tenant's rows instead. It now runs as B. A binding and the admin
flag still win, and with no binding and no context nothing changes.
"""

import asyncio
from types import SimpleNamespace

import pytest

from core.database import _apply_bound_tenant, transaction_tenant
from core.tenant_context import TenantContext, clear_tenant_context


class _Connection:
    def __init__(self):
        self.calls = []

    def execute(self, statement, params=None):
        self.calls.append((str(statement), dict(params or {})))


def _begin(info=None):
    """Run the after-begin listener for a session with this info; return what it set."""
    connection = _Connection()
    _apply_bound_tenant(SimpleNamespace(info=dict(info or {})), None, connection)
    return connection.calls


def _tenant_set(calls):
    for sql, params in calls:
        if "app.current_tenant_id" in sql:
            return params["tenant_id"]
    return None


@pytest.fixture(autouse=True)
def _no_context():
    clear_tenant_context()
    yield
    clear_tenant_context()


def test_no_binding_and_no_context_keeps_the_connect_default():
    assert transaction_tenant(SimpleNamespace(info={})) is None
    assert _begin() == []


def test_an_unbound_session_inside_a_tenants_context_runs_as_that_tenant():
    with TenantContext("tenant-b"):
        assert _tenant_set(_begin()) == "tenant-b"


def test_an_explicit_binding_wins_over_the_context():
    with TenantContext("tenant-b"):
        assert _tenant_set(_begin({"tenant_id": "tenant-a"})) == "tenant-a"


def test_the_admin_flag_still_applies_with_a_context():
    with TenantContext("tenant-b"):
        calls = _begin({"is_admin": True})
    assert any("app.is_admin" in sql for sql, _ in calls)
    assert _tenant_set(calls) == "tenant-b"


def test_the_context_is_read_at_each_begin_not_when_the_session_was_made():
    session_info = {}
    with TenantContext("tenant-a"):
        assert _tenant_set(_begin(session_info)) == "tenant-a"
    assert _begin(session_info) == []


@pytest.mark.asyncio
async def test_concurrent_tasks_of_different_tenants_never_see_each_others_tenant():
    seen = {}
    both_inside = asyncio.Barrier(2)

    async def run(tenant_id):
        with TenantContext(tenant_id):
            await both_inside.wait()  # both contexts are set before either begins
            results = []
            for _ in range(20):
                results.append(_tenant_set(_begin()))
                await asyncio.sleep(0)
            seen[tenant_id] = set(results)

    await asyncio.gather(run("tenant-a"), run("tenant-b"))
    assert seen == {"tenant-a": {"tenant-a"}, "tenant-b": {"tenant-b"}}
