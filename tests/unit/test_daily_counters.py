"""Per-tenant daily counters in Postgres (G96): atomic under concurrency, forced RLS.

Hosted runs no Redis, so limits that must hold across instances count in the
``daily_counters`` table. Real database, as the application role.
"""
import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from core.daily_counters import CounterUnavailable, bump, bump_if_under, read


@pytest.fixture
def app_session_maker(test_engine, monkeypatch):
    """The application's own role and session defaults, on a NullPool engine (one per test loop)."""
    import core.database as database
    from core.config import get_settings

    engine = create_async_engine(str(get_settings().DATABASE_URL), poolclass=NullPool,
                                 connect_args={"server_settings": database._SESSION_DEFAULTS})
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(database, "get_session_maker", lambda: maker)
    return maker


@pytest_asyncio.fixture
async def tenant(app_session_maker):
    tenant_id = f"test-dc-{uuid.uuid4().hex[:8]}"
    yield tenant_id
    async with app_session_maker() as db:
        db.info["is_admin"] = True
        await db.execute(text("DELETE FROM daily_counters WHERE tenant_id LIKE :t"), {"t": f"{tenant_id}%"})
        await db.commit()


@pytest.mark.asyncio
async def test_runs_as_the_application_role(app_session_maker):
    async with app_session_maker() as db:
        bypass = (await db.execute(text(
            "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user"))).scalar()
    assert bypass is False, "must run as the application role, which RLS applies to"


@pytest.mark.asyncio
async def test_bump_is_atomic_under_concurrency(tenant):
    await asyncio.gather(*(bump(tenant, "checks", Decimal(1)) for _ in range(50)))
    assert await read(tenant, "checks") == Decimal(50)


@pytest.mark.asyncio
async def test_bump_returns_the_new_value(tenant):
    assert await bump(tenant, "spend", Decimal("0.25")) == Decimal("0.25")
    assert await bump(tenant, "spend", Decimal("0.50")) == Decimal("0.75")


@pytest.mark.asyncio
async def test_bump_if_under_never_exceeds_limit_concurrently(tenant):
    results = await asyncio.gather(
        *(bump_if_under(tenant, "checks", Decimal(1), Decimal(10)) for _ in range(20)))
    assert sum(1 for ok, _ in results if ok) == 10
    assert all(current <= Decimal(10) for _, current in results)
    assert await read(tenant, "checks") == Decimal(10)


@pytest.mark.asyncio
async def test_bump_if_under_refuses_a_first_amount_over_the_limit(tenant):
    assert await bump_if_under(tenant, "checks", Decimal(11), Decimal(10)) == (False, Decimal(0))
    assert await read(tenant, "checks") == Decimal(0)


@pytest.mark.asyncio
async def test_read_is_zero_without_a_row(tenant):
    assert await read(tenant, "never-bumped") == Decimal(0)


@pytest.mark.asyncio
async def test_days_count_separately(tenant):
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    await bump(tenant, "checks", Decimal(5), day=yesterday)
    assert await read(tenant, "checks") == Decimal(0)
    assert await read(tenant, "checks", day=yesterday) == Decimal(5)


@pytest.mark.asyncio
async def test_a_tenant_cannot_see_another_tenants_counters(tenant, app_session_maker):
    other = f"{tenant}-b"
    await bump(tenant, "checks", Decimal(3))
    from core.database import bind_session_tenant

    async with app_session_maker() as db:
        bind_session_tenant(db, other)
        visible = (await db.execute(text("SELECT count(*) FROM daily_counters WHERE tenant_id = :t"),
                                    {"t": tenant})).scalar()
    assert visible == 0


@pytest.mark.asyncio
async def test_daily_counters_has_forced_rls(app_session_maker):
    async with app_session_maker() as db:
        row = (await db.execute(text(
            "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = 'daily_counters'"
        ))).one()
    assert tuple(row) == (True, True)


@pytest.mark.asyncio
async def test_database_errors_raise_counter_unavailable(monkeypatch):
    import core.database as database

    def broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(database, "get_session_maker", lambda: broken)
    for call in (bump("t", "k", Decimal(1)), read("t", "k"), bump_if_under("t", "k", Decimal(1), Decimal(2))):
        with pytest.raises(CounterUnavailable):
            await call
