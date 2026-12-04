"""Database configuration with async SQLAlchemy."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import AsyncGenerator, AsyncIterator, Dict, Iterator, Optional
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    create_async_engine,
    async_sessionmaker,
)
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy import String, DateTime, event, func, text
import uuid
from datetime import datetime
import logging

from .config import get_settings
from .tenant_context import get_current_tenant_id, get_tenant_id_or_none, DEFAULT_TENANT_ID

logger = logging.getLogger(__name__)


# Create engine and session maker lazily
_engine = None
_async_session_maker = None

# Every connection starts with these RLS settings.
# - app.current_tenant_id: a valid tenant context. On Cloud SQL the postgres
#   user is NOT a true SUPERUSER, so FORCE ROW LEVEL SECURITY is enforced;
#   get_db() overrides it per request.
# - app.is_admin: a session-level 'false', so a transaction-local
#   `SET LOCAL app.is_admin = 'true'` reverts to 'false' when its transaction
#   ends. Without a session value it reverts to '', which the policies' ::boolean
#   cast rejects, and every later RLS query on that pooled connection fails.
_SESSION_DEFAULTS = {
    "app.current_tenant_id": DEFAULT_TENANT_ID,
    "app.is_admin": "false",
}


# What the current task is doing, for pg_stat_activity: a background worker names itself with
# db_activity(), and its transactions show application_name "<engine name>:<worker>". Requests
# leave it unset, so their connections show the engine name alone.
_db_activity: ContextVar[Optional[str]] = ContextVar("db_activity", default=None)


@contextmanager
def db_activity(label: str) -> Iterator[None]:
    """Name the database work this task (and tasks it starts) does, while the block runs."""
    token = _db_activity.set(label)
    try:
        yield
    finally:
        _db_activity.reset(token)


def activity_application_name(engine_name: str) -> str:
    """The application_name a connection of ``engine_name`` shows for the current task's work."""
    activity = _db_activity.get()
    return f"{engine_name}:{activity}"[:63] if activity else engine_name


def connection_server_settings(role: str = "pool") -> Dict[str, str]:
    """Connect-time settings for an engine: the RLS defaults plus a name pg_stat_activity shows.

    ``role`` is ``pool`` for the request pool, ``system`` and ``audit`` for the unpooled engines.
    """
    settings = get_settings()
    name = f"aictrlnet-{settings.EDITION.lower()}" + ("" if role == "pool" else f"-{role}")
    server_settings = {**_SESSION_DEFAULTS, "application_name": name}
    if settings.DB_IDLE_IN_TRANSACTION_TIMEOUT_MS > 0:
        server_settings["idle_in_transaction_session_timeout"] = str(
            settings.DB_IDLE_IN_TRANSACTION_TIMEOUT_MS)
    return server_settings


def get_engine():
    """Get or create the async engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        if settings.ENVIRONMENT == "test":
            # In-process test harnesses run each test on its own event loop;
            # pooled asyncpg connections are loop-bound and blow up when a
            # later test checks one out ("attached to a different loop").
            # NullPool gives every session a fresh same-loop connection —
            # the same choice the editions' test conftest engines make.
            from sqlalchemy.pool import NullPool
            _engine = create_async_engine(
                str(settings.DATABASE_URL),
                echo=False,
                future=True,
                poolclass=NullPool,
                connect_args={"server_settings": connection_server_settings("pool")},
            )
            return _engine
        _engine = create_async_engine(
            str(settings.DATABASE_URL),
            echo=False,
            future=True,
            # Per-worker pool sized so all editions × all workers × pool
            # fit under postgres max_connections (300). With 4 uvicorn
            # workers per edition × 3 editions, each worker can hold up to
            # pool_size + max_overflow = 20 connections, totaling 240 —
            # leaving 60 for postgres management. If you bump workers
            # beyond 4 per edition, lower these defaults proportionally
            # OR raise postgres max_connections. On top of this pool, the
            # MCP audit engine (NullPool, mcp_server/self_server.py) can
            # hold up to AUDIT_MAX_CONCURRENCY (4) more connections per
            # Enterprise worker.
            pool_size=settings.MAX_CONNECTIONS_COUNT,
            max_overflow=getattr(settings, "MAX_OVERFLOW_COUNT", 10),
            pool_pre_ping=True,
            pool_recycle=300,
            pool_timeout=settings.DB_POOL_TIMEOUT,
            connect_args={"server_settings": connection_server_settings("pool")},
        )
    return _engine


def bind_session_tenant(session: AsyncSession, tenant_id: str) -> None:
    """Bind a session to a tenant for RLS, for the session's whole life.

    The binding is applied transaction-locally at every transaction begin, so
    it survives commit, rollback and a session that releases its connection
    mid-request (the conversation turn does, before every LLM round). When a
    transaction ends the setting reverts to the connect-time default tenant, so
    a pooled connection never carries this tenant to the next session that
    checks it out: nothing resets a connection when it returns to the pool.
    """
    session.info["tenant_id"] = tenant_id


def session_tenant(session: AsyncSession) -> str:
    """The tenant a session's rows belong to: the one RLS checks them against."""
    return session.info.get("tenant_id") or get_current_tenant_id()


def transaction_tenant(session) -> Optional[str]:
    """The tenant a transaction of this session runs as, or None for the connect default.

    The session's own binding wins. Without one, the tenant of the task that
    begins the transaction (``TenantContext``, ``tenant_session``, a request):
    a session opened inside tenant B's run reads and writes as B, the tenant
    ``writer_tenant`` already stamps on its rows, never as default-tenant. With
    neither, None: the connection keeps its connect-time default.

    Read at every transaction begin, in the task that begins it, so a session
    shared by tasks of different tenants takes each task's own tenant.
    """
    return session.info.get("tenant_id") or get_tenant_id_or_none()


@event.listens_for(Session, "after_begin")
def _apply_bound_tenant(session, transaction, connection):
    # One round trip for every transaction-local setting this transaction needs.
    calls, params = [], {}
    tenant_id = transaction_tenant(session)
    if tenant_id:
        calls.append("set_config('app.current_tenant_id', :tenant_id, true)")
        params["tenant_id"] = tenant_id
    if session.info.get("is_admin"):
        calls.append("set_config('app.is_admin', 'true', true)")
    if _db_activity.get():
        base = session.info.get("db_engine_name") or connection_server_settings("pool")["application_name"]
        calls.append("set_config('application_name', :application_name, true)")
        params["application_name"] = activity_application_name(base)
    if calls:
        connection.execute(text("SELECT " + ", ".join(calls)), params)


def get_session_maker():
    """Get or create the async session maker."""
    global _async_session_maker
    if _async_session_maker is None:
        _async_session_maker = async_sessionmaker(
            get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _async_session_maker

# Base, TimestampMixin, and UUIDMixin are imported from models.base above

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency to get database session with tenant context.

    Sets PostgreSQL session variable for Row-Level Security (RLS).
    All queries will be automatically filtered by tenant_id.
    """
    async with get_session_maker()() as session:
        try:
            # Tenant context for RLS, re-applied at every transaction begin
            # (see bind_session_tenant).
            # Only a tenant a principal named: an unattributed request stays
            # unbound, so writer_tenant() refuses instead of stamping a fallback.
            tenant_id = get_tenant_id_or_none()
            if tenant_id:
                bind_session_tenant(session, tenant_id)
            yield session
            # Don't auto-commit - let the service layer handle it
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def closing_session(stream: AsyncIterator, session: AsyncSession) -> AsyncIterator:
    """Close a request-scoped session when a streaming response ends.

    FastAPI (>= 0.106) runs get_db's cleanup before a StreamingResponse starts
    sending, so a generator that keeps using the session re-opens it on a fresh
    connection that nothing returns (one leaked connection per streamed turn,
    1 Oct 2026). Wrap the generator: StreamingResponse(closing_session(gen(), db)).
    """
    try:
        async for chunk in stream:
            yield chunk
    finally:
        await session.close()


async def get_admin_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency to get admin database session (bypasses RLS).

    Use this for:
    - Migrations
    - System operations
    - Admin tasks that need cross-tenant access

    WARNING: Only use for legitimate admin operations!
    """
    async with get_session_maker()() as session:
        try:
            # Admin flag to bypass RLS policies, applied transaction-locally at
            # every transaction begin so it never reaches the next pooled session.
            session.info["is_admin"] = True
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Initialize database - migrations must be run separately."""
    # Import all models here to ensure they're registered
    from models import community  # noqa
    # Business and Enterprise models are in their respective editions
    
    # Don't create tables - rely on migrations
    logger.info("Database initialization - relying on migrations")
    logger.info("Run migrations with: ./run-migrations.sh")


async def close_db() -> None:
    """Close database connections."""
    if _engine is not None:
        await _engine.dispose()