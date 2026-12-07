"""Running out of database connections is a 503 and a backoff, never a hang or a traceback storm.

Hosted Cloud SQL allows about 22 application connections across every instance of both
revisions during a deploy. A request that can't get one answers 503 with Retry-After; a
background poller logs one line and backs off; the unpooled engines share a small cap that
fails fast instead of waiting forever, and a nested session in the same task can't deadlock it.
"""
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sqlalchemy import exc as sa_exc

from core import db_capacity
from core.background_workers import Backoff
from core.db_capacity import is_db_unavailable, unpooled_connection_permit


def _raised_from(path: str, exc: BaseException) -> BaseException:
    """An exception whose traceback runs through a file at ``path`` (a driver's module)."""
    namespace = {"exc": exc}
    exec(compile("def boom():\n    raise exc\n", path, "exec"), namespace)
    try:
        namespace["boom"]()
    except BaseException as caught:  # noqa: BLE001
        return caught


class TooManyConnectionsError(Exception):
    pass


# --- what counts as "the database is unavailable" ------------------------------------------


def test_a_full_pool_too_many_connections_and_a_driver_connect_failure_are_unavailable():
    assert is_db_unavailable(sa_exc.TimeoutError("QueuePool limit of size 2 overflow 0 reached"))
    wrapped = sa_exc.DBAPIError("connect", {}, TooManyConnectionsError("remaining connection slots"))
    assert is_db_unavailable(wrapped)
    assert is_db_unavailable(_raised_from("/usr/lib/python3/asyncpg/connect_utils.py", TimeoutError()))
    assert is_db_unavailable(_raised_from("/usr/lib/python3/asyncpg/connect_utils.py",
                                          ConnectionRefusedError(111, "refused")))
    try:
        try:
            raise sa_exc.TimeoutError("pool")
        except sa_exc.TimeoutError as inner:
            raise RuntimeError("tick failed") from inner
    except RuntimeError as outer:
        assert is_db_unavailable(outer)


def test_ordinary_errors_and_non_database_timeouts_are_not():
    assert not is_db_unavailable(ValueError("bad row"))
    assert not is_db_unavailable(sa_exc.IntegrityError("insert", {}, Exception("duplicate key")))
    assert not is_db_unavailable(_raised_from("/srv/app/services/http_client.py", TimeoutError()))
    assert not is_db_unavailable(None)


# --- the unpooled-engine cap ---------------------------------------------------------------


def _settings(cap=1, timeout=0.2):
    return SimpleNamespace(UNPOOLED_DB_CONNECTIONS=cap, DB_POOL_TIMEOUT=timeout)


@pytest.mark.asyncio
async def test_a_second_task_waits_for_the_slot_then_fails_fast_with_a_clear_error():
    with patch.object(db_capacity, "get_settings", lambda: _settings(cap=1, timeout=0.2)):
        holding = asyncio.Event()
        release = asyncio.Event()

        async def holder():
            async with unpooled_connection_permit():
                holding.set()
                await release.wait()

        task = asyncio.create_task(holder())
        try:
            await asyncio.wait_for(holding.wait(), timeout=10)
        except asyncio.TimeoutError:
            task.cancel()
            pytest.fail("the holder never took its permit within 10 s", pytrace=False)
        started = asyncio.get_running_loop().time()
        with pytest.raises(sa_exc.TimeoutError, match="UNPOOLED_DB_CONNECTIONS=1"):
            async with unpooled_connection_permit():
                pass
        assert asyncio.get_running_loop().time() - started < 2
        release.set()
        await task
        async with unpooled_connection_permit():  # freed once the holder leaves
            pass


@pytest.mark.asyncio
async def test_a_nested_session_in_the_same_task_reuses_its_permit_instead_of_deadlocking(caplog):
    with patch.object(db_capacity, "get_settings", lambda: _settings(cap=1, timeout=0.2)), \
            caplog.at_level(logging.WARNING, logger="core.db_capacity"):
        async with unpooled_connection_permit():
            async with unpooled_connection_permit():
                pass
        assert "Nested unpooled database session" in caplog.text
        async with unpooled_connection_permit():  # the outer permit was released, once
            pass


@pytest.mark.asyncio
async def test_a_permit_left_in_another_context_still_frees_its_slot():
    # An async-generator fixture or dependency can end its block in a different Context from
    # the one it entered (pytest-asyncio runs fixture teardown that way): the slot must still be
    # freed, or at a cap of 1 every later unpooled session waits out the timeout.
    import contextvars

    with patch.object(db_capacity, "get_settings", lambda: _settings(cap=1, timeout=0.2)):
        permit = unpooled_connection_permit()
        await contextvars.copy_context().run(asyncio.ensure_future, permit.__aenter__())
        await contextvars.copy_context().run(asyncio.ensure_future, permit.__aexit__(None, None, None))
        async with unpooled_connection_permit():
            pass


@pytest.mark.asyncio
async def test_after_a_permit_left_elsewhere_the_entering_task_takes_a_real_slot_again():
    # The entering context still remembers its task as the holder; that stale mark must not
    # pass for a held permit, or the next session there runs without a slot.
    import contextvars

    with patch.object(db_capacity, "get_settings", lambda: _settings(cap=1, timeout=0.2)):
        permit = unpooled_connection_permit()
        await permit.__aenter__()
        await asyncio.create_task(permit.__aexit__(None, None, None), context=contextvars.copy_context())
        async with unpooled_connection_permit():
            assert db_capacity._semaphore().locked()


@pytest.mark.asyncio
async def test_the_cap_admits_as_many_holders_as_it_allows():
    with patch.object(db_capacity, "get_settings", lambda: _settings(cap=2, timeout=0.2)):
        inside, release = [], asyncio.Event()

        async def holder():
            async with unpooled_connection_permit():
                inside.append(1)
                await release.wait()

        tasks = [asyncio.create_task(holder()) for _ in range(2)]
        await asyncio.sleep(0.05)
        assert len(inside) == 2
        with pytest.raises(sa_exc.TimeoutError):
            async with unpooled_connection_permit():
                pass
        release.set()
        await asyncio.gather(*tasks)


# --- pollers back off ----------------------------------------------------------------------


def test_backoff_doubles_while_the_database_is_down_and_resets_when_it_answers(caplog):
    backoff = Backoff("probe_worker", tick_seconds=10, cap_seconds=60)
    with caplog.at_level(logging.WARNING, logger="core.background_workers"):
        assert backoff.failed(sa_exc.TimeoutError("pool")) is True
        assert backoff.delay() == 20
        assert backoff.failed(sa_exc.TimeoutError("pool")) is True
        assert backoff.delay() == 40
        backoff.failed(sa_exc.TimeoutError("pool"))
        assert backoff.delay() == 60  # capped
    assert "probe_worker: database unavailable" in caplog.text and "Traceback" not in caplog.text
    backoff.succeeded()
    assert backoff.delay() == 10


def test_backoff_leaves_other_errors_to_the_caller():
    backoff = Backoff("probe_worker", tick_seconds=10)
    assert backoff.failed(ValueError("bad row")) is False
    assert backoff.delay() == 10


# --- requests answer 503 -------------------------------------------------------------------


async def _call(app):
    from middleware.error_boundary import ErrorBoundaryMiddleware

    sent = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/probe", "headers": []}
    await ErrorBoundaryMiddleware(app)(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    return start["status"], dict(start["headers"])


@pytest.mark.asyncio
async def test_a_request_that_gets_no_connection_answers_503_with_retry_after():
    async def app(scope, receive, send):
        raise sa_exc.TimeoutError("QueuePool limit of size 2 overflow 0 reached")

    status, headers = await _call(app)
    assert status == 503 and headers[b"retry-after"] == b"5"


@pytest.mark.asyncio
async def test_any_other_unhandled_error_is_still_a_500():
    async def app(scope, receive, send):
        raise ValueError("bug")

    status, _ = await _call(app)
    assert status == 500
