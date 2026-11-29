"""Database capacity: telling "the database is unavailable" apart, and capping unpooled engines.

Hosted Cloud SQL (db-f1-micro) allows about 22 application connections, shared by every
instance of every revision during a deploy's rollover. Two things keep the platform inside that:

- ``is_db_unavailable(exc)`` recognises a pool timeout, "too many connections" and a refused
  or timed-out connect, so a request answers 503 with Retry-After (``ErrorBoundaryMiddleware``)
  and a background poller backs off with one warning line (``core.background_workers.Backoff``)
  instead of a 500 and a traceback on every tick.
- ``unpooled_connection_permit()`` caps the connections held at once by the engines that sit
  outside the request pool (``system_session`` and the MCP audit engine, both NullPool) at
  ``UNPOOLED_DB_CONNECTIONS`` per process. A task that already holds a permit reuses it, so a
  nested system session never waits on itself.
"""

import asyncio
import logging
import weakref
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import AsyncIterator, Optional

from sqlalchemy import exc as sa_exc

from core.config import get_settings

logger = logging.getLogger(__name__)

_DB_MODULES = ("asyncpg", "sqlalchemy")


def _raised_in_db_driver(exc: BaseException) -> bool:
    tb = exc.__traceback__
    while tb is not None:
        filename = tb.tb_frame.f_code.co_filename
        if any(f"/{name}/" in filename for name in _DB_MODULES):
            return True
        tb = tb.tb_next
    return False


def _is_unavailable(exc: BaseException) -> bool:
    if isinstance(exc, sa_exc.TimeoutError):  # QueuePool limit reached, or the unpooled cap
        return True
    if isinstance(exc, sa_exc.DBAPIError) and exc.connection_invalidated:
        return True
    name = type(exc).__name__
    if name in ("TooManyConnectionsError", "CannotConnectNowError", "ConnectionDoesNotExistError"):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError, asyncio.TimeoutError, OSError)):
        # Only when the driver raised it: a timed-out HTTP call in a tick is not the database.
        return _raised_in_db_driver(exc)
    return False


def is_db_unavailable(exc: Optional[BaseException]) -> bool:
    """True when ``exc`` (or what it wraps) means no database connection could be had."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if _is_unavailable(exc):
            return True
        exc = getattr(exc, "orig", None) or exc.__cause__ or exc.__context__
    return False


# --- the unpooled-engine cap ---------------------------------------------------------------

# Per event loop: a semaphore that has blocked stays bound to its loop (pytest-asyncio runs a
# loop per test), and the weak keys let finished loops be collected.
_semaphores: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
# The permit a task holds: a mutable record, cleared on release from whichever Context the
# block ends in, so a mark left behind in the entering context never passes for a held slot.
_holder: ContextVar[Optional[dict]] = ContextVar("unpooled_permit_holder", default=None)


def _semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(max(1, get_settings().UNPOOLED_DB_CONNECTIONS))
        _semaphores[loop] = sem
    return sem


@asynccontextmanager
async def unpooled_connection_permit() -> AsyncIterator[None]:
    """Hold one of the process's unpooled connection slots for the block.

    Waits up to ``DB_POOL_TIMEOUT`` seconds, then raises ``sqlalchemy.exc.TimeoutError`` like a
    full request pool does, so callers and the error boundary treat both the same way.
    """
    task = asyncio.current_task()
    held = _holder.get()
    if task is not None and held is not None and held["task"] is task and held["active"]:
        # Reuse rather than wait on ourselves (a deadlock at a cap of 1). It is one more real
        # connection than the cap, so say where: nesting should be removed, not relied on.
        logger.warning("Nested unpooled database session in task %s reuses its permit",
                       task.get_name())
        yield
        return
    sem = _semaphore()
    timeout = get_settings().DB_POOL_TIMEOUT
    try:
        await asyncio.wait_for(sem.acquire(), timeout=timeout)
    except asyncio.TimeoutError as e:
        raise sa_exc.TimeoutError(
            f"No unpooled database connection free within {timeout}s "
            f"(UNPOOLED_DB_CONNECTIONS={get_settings().UNPOOLED_DB_CONNECTIONS})"
        ) from e
    permit = {"task": task, "active": True}
    token = _holder.set(permit)
    try:
        yield
    finally:
        permit["active"] = False
        sem.release()
        try:
            _holder.reset(token)
        except ValueError:
            # Left in another Context (an async-generator fixture or dependency can end there):
            # the entering context keeps its mark, but the mark is now inactive.
            pass


# --- finding leaked transactions -----------------------------------------------------------


async def idle_in_transaction(conn, older_than_seconds: float, name_prefix: str = "aictrlnet") -> list:
    """Sessions of ours (application_name starting ``name_prefix``) idle inside a transaction
    for longer than ``older_than_seconds``: a transaction someone opened and never ended, holding
    a connection (and its locks) while the code awaited something else."""
    from sqlalchemy import text

    rows = await conn.execute(text(
        "SELECT pid, application_name, EXTRACT(EPOCH FROM now() - state_change) AS idle_seconds, "
        "left(query, 200) AS last_query FROM pg_stat_activity "
        "WHERE datname = current_database() AND state = 'idle in transaction' "
        "AND application_name LIKE :prefix "
        "AND now() - state_change > make_interval(secs => :older_than)"
    ), {"prefix": f"{name_prefix}%", "older_than": older_than_seconds})
    return [dict(row._mapping) for row in rows]
