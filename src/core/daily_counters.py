"""Per-tenant daily counters in Postgres (models/daily_counter.py, G96).

Each call is one statement on its own session bound to the tenant, so a bump is
atomic however many instances race, and needs no Redis (hosted runs none). Any
database error raises ``CounterUnavailable``: callers enforcing a limit treat
that as over the limit.
"""

import logging
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import AsyncIterator, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


class CounterUnavailable(Exception):
    """The counter could not be read or written."""


_UPSERT = """
    INSERT INTO daily_counters (tenant_id, counter_key, day, value, updated_at)
    VALUES (:tenant_id, :key, :day, :amount, now())
    ON CONFLICT (tenant_id, counter_key, day)
    DO UPDATE SET value = daily_counters.value + EXCLUDED.value, updated_at = now()
"""
_RETURNING = " RETURNING value"
_UNDER_LIMIT = " WHERE daily_counters.value + EXCLUDED.value <= :limit"
_READ = "SELECT value FROM daily_counters WHERE tenant_id = :tenant_id AND counter_key = :key AND day = :day"


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


@asynccontextmanager
async def tenant_session(tenant_id: str) -> AsyncIterator[AsyncSession]:
    """A session bound to the tenant, run with the tenant as the current one: the
    Community counterpart of Business's ``rls_sessions.tenant_session``."""
    from core.database import bind_session_tenant, get_session_maker
    from core.tenant_context import get_tenant_id_or_none, set_current_tenant_id

    previous = get_tenant_id_or_none()
    set_current_tenant_id(tenant_id)
    try:
        async with get_session_maker()() as session:
            bind_session_tenant(session, tenant_id)
            yield session
    finally:
        set_current_tenant_id(previous)


async def bump(tenant_id: str, key: str, amount: Decimal, day: Optional[date] = None) -> Decimal:
    """Add ``amount`` to today's (or ``day``'s) counter; returns the new value."""
    params = {"tenant_id": tenant_id, "key": key, "day": day or utc_today(), "amount": Decimal(amount)}
    try:
        async with tenant_session(tenant_id) as db:
            value = (await db.execute(text(_UPSERT + _RETURNING), params)).scalar_one()
            await db.commit()
            return Decimal(value)
    except Exception as e:
        raise CounterUnavailable(f"daily counter {key!r} not bumped: {e}") from e


async def read(tenant_id: str, key: str, day: Optional[date] = None) -> Decimal:
    """Today's (or ``day``'s) value; 0 when nothing has been counted."""
    params = {"tenant_id": tenant_id, "key": key, "day": day or utc_today()}
    try:
        async with tenant_session(tenant_id) as db:
            value = (await db.execute(text(_READ), params)).scalar_one_or_none()
            return Decimal(value) if value is not None else Decimal(0)
    except Exception as e:
        raise CounterUnavailable(f"daily counter {key!r} not read: {e}") from e


async def bump_if_under(tenant_id: str, key: str, amount: Decimal, limit: Decimal) -> Tuple[bool, Decimal]:
    """Add ``amount`` to today's counter only if the result stays within ``limit``.

    Returns ``(True, new value)``, or ``(False, current value)`` when the bump would
    go over. Check and count are one statement, so concurrent callers can never
    together pass the limit."""
    amount, limit = Decimal(amount), Decimal(limit)
    params = {"tenant_id": tenant_id, "key": key, "day": utc_today(), "amount": amount, "limit": limit}
    try:
        async with tenant_session(tenant_id) as db:
            if amount > limit:  # the WHERE guards only the update; a first insert must not pass either
                current = (await db.execute(text(_READ), params)).scalar_one_or_none()
                return False, Decimal(current) if current is not None else Decimal(0)
            value = (await db.execute(text(_UPSERT + _UNDER_LIMIT + _RETURNING), params)).scalar_one_or_none()
            if value is not None:
                await db.commit()
                return True, Decimal(value)
            current = (await db.execute(text(_READ), params)).scalar_one_or_none()
            return False, Decimal(current) if current is not None else Decimal(0)
    except Exception as e:
        raise CounterUnavailable(f"daily counter {key!r} not bumped: {e}") from e
