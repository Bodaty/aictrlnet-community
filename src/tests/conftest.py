"""Pytest configuration for tests."""


# --- BEGIN outbound-egress guard (identical in every conftest — see tests/smoke_common/egress_guard.py) ---
# Runs before any application import: contact.py computes SENDGRID_ENABLED at
# module scope, so a credential scrub that happens later changes nothing. The
# walk locates tests/smoke_common from any depth, including inside the edition
# containers, where only parts of the repo are mounted.
import os as _egress_os
import sys as _egress_sys

_egress_root = _egress_os.path.dirname(_egress_os.path.abspath(__file__))
while not _egress_os.path.isfile(
    _egress_os.path.join(_egress_root, "tests", "smoke_common", "egress_guard.py")
):
    _egress_parent = _egress_os.path.dirname(_egress_root)
    if _egress_parent == _egress_root:
        raise RuntimeError(
            "tests/smoke_common/egress_guard.py not found above "
            f"{_egress_os.path.abspath(__file__)}. The guard that stops test runs "
            "from reaching live third parties cannot be loaded, so this refuses "
            "to collect rather than running unprotected."
        )
    _egress_root = _egress_parent

if _egress_os.path.join(_egress_root, "tests") not in _egress_sys.path:
    _egress_sys.path.insert(0, _egress_os.path.join(_egress_root, "tests"))

from smoke_common.egress_guard import install_test_egress_guard  # noqa: E402

install_test_egress_guard()
# --- END outbound-egress guard ---
from smoke_common.db_probe import require_database  # noqa: E402

import pytest
import asyncio
import os
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.pool import NullPool
from core.config import get_settings  # the editions' own connection, never a fallback login

# Set test environment
os.environ["ENVIRONMENT"] = "test"
os.environ["EDITION"] = "community"
# Don't override DATABASE_URL - let it use the container's existing value


@pytest.fixture(scope="session")
def test_engine():
    """Create test database engine."""
    # Use the production database for integration tests (will rollback changes)
    database_url = str(get_settings().DATABASE_URL)
    require_database(database_url)

    engine = create_async_engine(
        database_url,
        echo=False,
        poolclass=NullPool,  # Use NullPool for tests to avoid connection issues
    )

    yield engine

    # NullPool holds no connections; dispose on a fresh loop at session end.
    asyncio.new_event_loop().run_until_complete(engine.dispose())


@pytest.fixture(scope="function")
async def db(test_engine) -> AsyncGenerator[AsyncSession, None]:
    """Create a fresh database session for each test."""
    async_session = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session() as session:
        try:
            yield session
            await session.rollback()  # Rollback after each test
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


@pytest.fixture(autouse=True)
async def cleanup_after_test():
    """Clean up after each test."""
    yield
    # Clean up adapter registry between tests
    try:
        from adapters.registry import adapter_registry
        # Clear any registered adapters
        if hasattr(adapter_registry, '_adapters'):
            adapter_registry._adapters.clear()
        if hasattr(adapter_registry, '_adapter_classes'):
            adapter_registry._adapter_classes.clear()
        if hasattr(adapter_registry, '_factories'):
            adapter_registry._factories.clear()
    except (ImportError, AttributeError):
        pass  # Registry may not exist or have different structure