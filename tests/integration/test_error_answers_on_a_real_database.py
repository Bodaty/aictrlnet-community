"""A database failure inside an API handler answers a reference, never the driver's text (real database).

History (6 Dec 2026, the third tranche of the error-text fix): catch-all handlers answered
`HTTPException(500, detail=f"Failed to ...: {exc}")`. When the failure came from the database, the
caller got SQLAlchemy's wrapped driver error: the statement it ran, its table and column names, and the
database's own words. Now they answer through core.error_refs.failure_answer. The repo-wide guard is
tests/integration/regressions/test_api_errors_carry_no_exception_text.py; this test shows the answer on
a real Postgres error.

Caught by our own review, no Trello card.
"""

from __future__ import annotations

import logging
import re
import sys
import uuid
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from smoke_common.db_probe import require_database

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_REPO_ROOT / "editions" / "community" / "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from api.v1.endpoints.personal_agent import get_onboarding_state  # noqa: E402
from core.config import get_settings  # the editions' own connection, never a fallback login

_DB_URL = str(get_settings().DATABASE_URL)


@pytest_asyncio.fixture
async def db():
    require_database(_DB_URL)
    engine = create_async_engine(_DB_URL, echo=False, poolclass=NullPool)
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with maker() as session:
        try:
            yield session
        finally:
            await session.rollback()
            await session.close()
    await engine.dispose()


@pytest.mark.asyncio
async def test_a_failed_database_read_answers_a_reference_not_the_drivers_error(db, caplog):
    # A statement that fails on the server leaves the transaction aborted, so the handler's own read
    # fails with Postgres's error, wrapped by SQLAlchemy with the statement it tried to run.
    with pytest.raises(Exception):
        await db.execute(text("SELECT 1 FROM no_such_table_for_the_error_answer_test"))

    with caplog.at_level(logging.ERROR):
        with pytest.raises(HTTPException) as caught:
            await get_onboarding_state(db=db, current_user={"id": str(uuid.uuid4()), "tenant_id": "default-tenant"})

    detail = caught.value.detail
    assert caught.value.status_code == 500
    match = re.fullmatch(r"Failed to get onboarding state \(ref ([0-9a-f]{12})\)", detail)
    assert match, detail
    for leaked in ("SQL", "transaction", "SELECT", "personal_agent", "asyncpg"):
        assert leaked not in detail, detail
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert f"[ref {match.group(1)}]" in logged and "get onboarding state failed" in logged
