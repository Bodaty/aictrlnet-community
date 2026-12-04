"""Budget alerts are stored in the caller's tenant and read back by the budget status (real database).

They used to live only in Redis (hosted runs none) and the write always failed, while the API
answered "saved"; the status never read any alert. An alert is now a row in
platform_budget_alerts, under forced row-level security, stamped with the tenant of the user who
set it (never a session's default-tenant fallback). It is evaluated when the status is asked for;
nothing sends notifications.
"""
import uuid
from datetime import datetime

import pytest
import pytest_asyncio
from sqlalchemy import text

from smoke_common.db_probe import require_database  # <repo>/tests is on sys.path via ../conftest.py
from core.config import get_settings  # the editions' own connection, never a fallback login

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture(autouse=True)
async def _fresh_engine():
    """Each test runs on its own event loop. Outside ENVIRONMENT=test the app's global engine pools
    its connections, and a connection opened on one test's loop fails on the next ("attached to a
    different loop"), so the engine is dropped around every test."""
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


async def _admin(sql, params):
    from core.database import get_session_maker

    async with get_session_maker()() as db:
        async with db.begin():
            await db.execute(text("SET LOCAL app.is_admin = 'true'"))
            result = await db.execute(text(sql), params)
            return result.fetchall() if result.returns_rows else None


@pytest_asyncio.fixture
async def people():
    """A user in each of two fresh tenants."""
    import os

    require_database(str(get_settings().DATABASE_URL))
    suffix = uuid.uuid4().hex[:8]
    a, b = {"id": str(uuid.uuid4()), "tenant_id": f"test-budget-a-{suffix}"}, \
        {"id": str(uuid.uuid4()), "tenant_id": f"test-budget-b-{suffix}"}
    for person in (a, b):
        await _admin("INSERT INTO users (id, email, username, hashed_password, is_active, is_superuser, tenant_id, "
                     "created_at, updated_at) VALUES (:id, :email, :id, 'x', true, false, :tenant, now(), now())",
                     {"id": person["id"], "email": f"{person['id']}@budget.example.com", "tenant": person["tenant_id"]})
    try:
        yield a, b
    finally:
        for person in (a, b):
            await _admin("DELETE FROM platform_executions WHERE credential_id IN "
                         "(SELECT id FROM platform_credentials WHERE user_id = :u)", {"u": person["id"]})
            await _admin("DELETE FROM platform_credentials WHERE user_id = :u", {"u": person["id"]})
            await _admin("DELETE FROM platform_budget_alerts WHERE user_id = :u", {"u": person["id"]})
            await _admin("DELETE FROM users WHERE id = :u", {"u": person["id"]})


def _bound(tenant):
    from core.database import bind_session_tenant, get_session_maker

    session = get_session_maker()()
    bind_session_tenant(session, tenant)
    return session


async def _save(person, session=None, **config):
    from api.v1.platform_integration import create_budget_alert
    from schemas.platform_integration import BudgetAlertConfig

    async with (session or _bound(person["tenant_id"])) as db:
        return await create_budget_alert(BudgetAlertConfig(**config), current_user=person, db=db)


async def _status(person):
    from api.v1.platform_integration import get_budget_status

    async with _bound(person["tenant_id"]) as db:
        return await get_budget_status(current_user=person, db=db)


async def _rows(user_id):
    return await _admin("SELECT tenant_id, monthly_limit, is_active FROM platform_budget_alerts WHERE user_id = :u",
                        {"u": user_id})


async def test_an_alert_is_saved_and_read_back_by_the_budget_status(people):
    a, _ = people
    saved = await _save(a, monthly_limit=100, daily_limit=20)
    assert saved["status"] == "saved" and "no notifications" in saved["evaluated"]

    status = await _status(a)
    assert status["alert"]["monthly_limit"] == 100 and status["alert"]["daily_limit"] == 20
    assert status["budget_status"] == "ok" and "no notifications" in status["evaluated"]


async def test_with_no_alert_the_status_says_so(people):
    a, _ = people
    status = await _status(a)
    assert status["budget_status"] == "no_alert" and status["alert"] is None


async def test_a_post_on_an_unbound_session_lands_in_the_callers_tenant(people):
    from core.database import get_session_maker

    a, _ = people
    await _save(a, session=get_session_maker()(), monthly_limit=100)
    assert [(row.tenant_id, row.is_active) for row in await _rows(a["id"])] == [(a["tenant_id"], True)]


async def test_another_tenant_cannot_read_the_alert(people):
    a, b = people
    await _save(a, monthly_limit=100)
    async with _bound(b["tenant_id"]) as db:
        seen = (await db.execute(text("SELECT count(*) FROM platform_budget_alerts WHERE user_id = :u"),
                                 {"u": a["id"]})).scalar()
    assert seen == 0


async def test_saving_again_replaces_the_alert(people):
    a, _ = people
    await _save(a, monthly_limit=100)
    await _save(a, monthly_limit=250)
    rows = await _rows(a["id"])
    assert [(float(row.monthly_limit), row.is_active) for row in rows] == [(250.0, True)]


async def test_limits_and_thresholds_fire_against_recorded_platform_spend(people):
    a, _ = people
    [credential] = await _admin(
        # The credential carries its owner's tenant (RLS sweep 4); the execution copies it by trigger.
        "INSERT INTO platform_credentials (name, platform, auth_method, encrypted_data, user_id, is_shared, "
        "created_at, updated_at, execution_count, tenant_id) VALUES ('budget test', 'n8n', 'api_key', 'x', :u, "
        "false, now(), now(), 0, :t) RETURNING id", {"u": a["id"], "t": a["tenant_id"]})
    await _admin(
        "INSERT INTO platform_executions (workflow_id, node_id, execution_id, platform, external_workflow_id, "
        "credential_id, input_data, status, started_at, estimated_cost, metadata) VALUES "
        "('wf', 'n', :e, 'n8n', 'ext', :c, '{}', 'completed', :at, 8500, '{}')",
        {"e": f"budget-{uuid.uuid4().hex[:8]}", "c": credential.id, "at": datetime.utcnow()})
    await _save(a, monthly_limit=100, daily_limit=50, alert_thresholds=[0.5, 0.8, 0.95])

    status = await _status(a)
    assert status["current_spend"]["monthly"] == 85.0 and status["budget_status"] == "alert"
    fired = {(alert["type"], alert.get("threshold")) for alert in status["alerts"]}
    assert fired == {("threshold_reached", 0.5), ("threshold_reached", 0.8), ("daily_limit_exceeded", None)}
