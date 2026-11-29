"""A test never inherits the app's pooled connections from an earlier test's event loop.

Gate at d671b255 (29 Nov 2026): test_skip_condition_continues_run failed with "attached to a
different loop" because an earlier test on the same xdist worker had left a connection in the
pool of core.database's global engine; pytest-asyncio gives each test its own loop. The unit
conftest now gives the global engine a fresh pool before every test.
"""
import pytest
from sqlalchemy import text

pytestmark = pytest.mark.asyncio


async def _query():
    from core.database import get_session_maker

    async with get_session_maker()() as db:
        return (await db.execute(text("SELECT 1"))).scalar()


async def test_a_test_leaves_a_connection_in_the_app_pool(test_engine):
    assert await _query() == 1


async def test_the_next_test_queries_on_its_own_loop(test_engine):
    assert await _query() == 1
