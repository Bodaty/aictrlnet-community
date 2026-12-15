"""Usage metrics are kept for every tenant the platform knows, whatever its id looks like.

History (found 7 Dec 2026): the usage tracker's flush kept a metric only when its tenant id parsed
as a UUID and dropped the rest with a debug line, so the API calls, tasks and executions of
``default-tenant`` and of any tenant with a named id were never recorded, and the usage report
showed none for them. The column is a string; the check guarded nothing.

Now a metric is kept for any tenant the tenants table holds, read on the flush's own session: bound
to the metric's tenant, row-level security shows that tenant's row and no other, so no admin session
is involved. A metric for an id the table doesn't hold is not written and is logged as a warning.

Real database, as the application role (asserted), the flush running as it does in the app.
Caught by our own review — no Trello card.
"""

import logging
import uuid

import pytest
from sqlalchemy import text

from core.tenant_context import DEFAULT_TENANT_ID, TenantContext

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
async def _fresh_engine():
    """Each test runs on its own event loop; the app's global engine must not carry connections
    from the previous one (as test_conversation_confirmation.py does)."""
    import core.database as database

    async def reset():
        if database._engine is not None:
            try:
                await database._engine.dispose()
            except Exception:
                pass  # connections from a closed loop cannot be closed cleanly; drop them
        database._engine = None
        database._async_session_maker = None

    await reset()
    yield
    await reset()


async def _admin():
    from core.database import get_session_maker

    session = get_session_maker()()
    session.info["is_admin"] = True
    return session


async def _as_application_role():
    from core.database import get_session_maker

    async with get_session_maker()() as db:
        return (await db.execute(text(
            "SELECT NOT (rolsuper OR rolbypassrls) FROM pg_roles WHERE rolname = current_user"))).scalar()


@pytest.fixture
async def named_tenant():
    from models.tenant import Tenant

    tenant_id = f"t-usage-{uuid.uuid4().hex[:8]}"
    async with await _admin() as admin:
        admin.add(Tenant(id=tenant_id, name=tenant_id, display_name="usage tenant", status="active",
                         is_default=False, settings={}, config={}, tenant_metadata={}))
        await admin.commit()
    yield tenant_id
    async with await _admin() as admin:
        await admin.execute(text("DELETE FROM usage_metrics WHERE tenant_id = :t"), {"t": tenant_id})
        await admin.execute(text("DELETE FROM tenants WHERE id = :t"), {"t": tenant_id})
        await admin.commit()


@pytest.fixture
def metric():
    name = f"usage_any_tenant_{uuid.uuid4().hex[:8]}"
    yield name


async def _written(metric):
    async with await _admin() as admin:
        rows = (await admin.execute(text(
            "SELECT tenant_id, value, count FROM usage_metrics WHERE metric_type = :m"), {"m": metric})).all()
        await admin.execute(text("DELETE FROM usage_metrics WHERE metric_type = :m"), {"m": metric})
        await admin.commit()
    return {tenant: (float(value), int(count)) for tenant, value, count in rows}


async def test_the_flush_runs_as_the_application_role():
    assert await _as_application_role(), "must run as the application role, which RLS applies to"


async def test_default_tenant_and_a_named_tenant_keep_their_usage(named_tenant, metric):
    from core.usage_tracker import UsageTracker

    tracker = UsageTracker()
    for tenant_id in (DEFAULT_TENANT_ID, named_tenant):
        tracker._buffer[f"{tenant_id}:{metric}"]["value"] += 3
        tracker._buffer[f"{tenant_id}:{metric}"]["count"] += 3
    # The flush loop carries whichever request's tenant started it.
    with TenantContext(named_tenant):
        await tracker.flush_buffer()
    async with await _admin() as admin:
        before = (await admin.execute(text(
            "SELECT count(*) FROM usage_metrics WHERE metric_type = :m"), {"m": metric})).scalar()
    assert before == 2

    # The usage report reads them back, each for its own tenant.
    for tenant_id in (DEFAULT_TENANT_ID, named_tenant):
        summary = await UsageTracker().get_usage_summary(tenant_id, metric_types=[metric])
        assert summary["metrics"][metric] == {"total_value": 3.0, "total_count": 3, "record_count": 1}, summary
    assert await _written(metric) == {DEFAULT_TENANT_ID: (3.0, 3), named_tenant: (3.0, 3)}


async def test_an_unknown_tenant_writes_nothing_and_says_so(metric, caplog):
    from core.usage_tracker import UsageTracker

    unknown = f"t-nobody-{uuid.uuid4().hex[:8]}"
    tracker = UsageTracker()
    tracker._buffer[f"{unknown}:{metric}"]["value"] += 1
    tracker._buffer[f"{unknown}:{metric}"]["count"] += 2
    with caplog.at_level(logging.WARNING, logger="core.usage_tracker"):
        await tracker.flush_buffer()
    assert await _written(metric) == {}
    assert any(unknown in r.getMessage() and "2 events" in r.getMessage() and r.levelno == logging.WARNING
               for r in caplog.records), [r.getMessage() for r in caplog.records]
