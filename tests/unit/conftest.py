"""Real-DB fixtures for the community unit tree (copied from
editions/business/tests/conftest.py:64-104 on 2026-09-10; that tree had none).
NullPool keeps this safe across pytest-asyncio's per-test event loops."""
import asyncio
from typing import AsyncGenerator
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from smoke_common.db_probe import require_database  # <repo>/tests is on sys.path via ../conftest.py's egress-guard block


@pytest.fixture(scope="session")
def test_engine():
    from core.config import get_settings

    database_url = str(get_settings().DATABASE_URL)
    require_database(database_url)
    engine = create_async_engine(database_url, echo=False, poolclass=NullPool)
    yield engine
    loop = asyncio.new_event_loop()
    loop.run_until_complete(engine.dispose())
    loop.close()


@pytest_asyncio.fixture(scope="function")
async def db(test_engine) -> AsyncGenerator[AsyncSession, None]:
    async_session = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as session:
        try:
            yield session
            await session.rollback()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


@pytest.fixture(autouse=True)
def _app_pool_starts_empty():
    """Every test starts the app's global engine (``core.database``) on a fresh pool.

    pytest-asyncio gives each test its own event loop, and a connection pooled by an earlier
    test belongs to that test's closed loop: the next test to check it out fails with "attached
    to a different loop" (test_app_pool_is_loop_local). ``dispose(close=False)`` drops the old
    pool without touching its connections, so nothing runs on a dead loop."""
    import core.database as database

    if database._engine is not None:
        database._engine.sync_engine.dispose(close=False)


@pytest.fixture(autouse=True)
def _no_task_left_in_a_module_holder():
    """Fail the test that leaves a task in a module-level task set (tests/smoke_common/
    task_leak_guard.py): the task belongs to this test's loop, and a later test that gathers
    the set fails on "a different loop", by order. The holders are emptied either way."""
    from smoke_common.task_leak_guard import check_and_clear

    check_and_clear()  # a leak from a test this guard didn't cover is not this test's
    yield
    leaks = check_and_clear()
    if leaks:
        pytest.fail("left asyncio tasks in module-level holders (await or cancel them, or "
                    "use a set of the test's own):\n  " + "\n  ".join(leaks), pytrace=False)


@pytest.fixture
def loop_local_app_sessions(monkeypatch):
    """The app's own sessions (``core.database.get_session_maker``) on a NullPool engine for
    this test's loop. Code under test that opens them would otherwise leave the app's pooled
    engine holding connections from a loop pytest-asyncio has closed, and the next test in
    the process to use it fails with "attached to a different loop"."""
    import core.database as database
    from core.config import get_settings

    engine = create_async_engine(str(get_settings().DATABASE_URL), poolclass=NullPool,
                                 connect_args={"server_settings": database._SESSION_DEFAULTS})
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(database, "get_session_maker", lambda: maker)
    return maker



@pytest.fixture
def ai_step_out_of_trial(monkeypatch):
    """The org's LLM settings, as the AI step reads them, are an org out of trial.

    Without this the step reads the tenant's settings from the database. A tenant row with no
    "llm" block reads as trial mode, and trial mode swaps the step's adapter for whatever
    ``_auto_select_adapter`` picks from the process-wide registry: the test's own adapter when
    nothing else is registered, 'claude' after another test on the same worker registered it
    (Beast gate, 29 Nov: 7 failures on a tree that passed on the laptop). AI-step unit tests
    use this so their result depends on neither database state nor test order."""
    from llm.org_llm_settings import OrgLLMSettings

    async def out_of_trial(tenant_id, db):
        return OrgLLMSettings(trial_mode=False)

    monkeypatch.setattr("llm.org_llm_settings.get_org_llm_settings", out_of_trial)


@pytest.fixture(autouse=True)
def _outside_dns_blocked():
    """Resolving an outside name fails in every unit test, on every lane (smoke_common/unit_dns_guard.py)."""
    from smoke_common.unit_dns_guard import outside_dns_blocked

    with outside_dns_blocked():
        yield


@pytest.fixture(autouse=True)
def _live_redis_down(request):
    """Every unit test runs with Redis down and the rate limiter's window empty, on every lane
    (smoke_common/unit_redis_guard.py). ``real_redis_connect`` keeps ``RedisCache.connect``."""
    from smoke_common.unit_redis_guard import live_redis_down

    with live_redis_down(enabled=request.node.get_closest_marker("real_redis_connect") is None):
        yield
