"""The role the editions connect as is one row-level security applies to.

Postgres exempts a superuser, a role with BYPASSRLS, and a table's owner (for any table whose RLS is
enabled but not forced). The dev and gate stacks migrated as `app`, the role the editions connect as,
so `app` owned every table and the tests could not see a tenant leak through an unforced policy: the
same gap hosted had as the owner `postgres`. Migrations and seeds now run as the owner; the editions,
and so these tests, connect as a role that is none of the three.
"""
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from core.config import get_settings
from core.db_role_check import ROLE_QUERY

pytestmark = pytest.mark.asyncio


async def test_the_editions_role_is_no_superuser_has_no_bypass_and_owns_no_table():
    # The URL the editions themselves connect with, not a test's own DSN.
    engine = create_async_engine(str(get_settings().DATABASE_URL), poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            role, superuser, bypass_rls, owned = (await conn.execute(text(ROLE_QUERY))).one()
            owners = dict((await conn.execute(text(
                "SELECT tableowner, count(*) FROM pg_tables WHERE schemaname = 'public' GROUP BY 1"))).all())
    finally:
        await engine.dispose()
    assert not superuser, f"the editions connect as {role}, a superuser"
    assert not bypass_rls, f"the editions connect as {role}, which has BYPASSRLS"
    assert owned == 0, (f"the editions connect as {role}, which owns {owned} table(s): run migrations as the "
                        f"owner (POSTGRES_MIGRATION_USER) and rebuild with `make fresh`. Owners: {owners}")
    assert owners, "no tables: the stack was not migrated"


@pytest.mark.asyncio
async def test_the_editions_role_cannot_truncate_or_alter_any_table():
    """TRUNCATE ignores row-level security: a role holding it could empty every tenant's rows of a
    table in one statement. The role gets exactly SELECT, INSERT, UPDATE and DELETE (selfhosted/
    app-role.sql, migrations/init-db-user.sql); TRIGGER and REFERENCES are schema work, the owner's."""
    engine = create_async_engine(str(get_settings().DATABASE_URL), poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            tables = (await conn.execute(text(
                "SELECT count(*) FROM pg_tables WHERE schemaname = 'public'"))).scalar()
            held = (await conn.execute(text(
                "SELECT c.relname, p.privilege FROM pg_class c "
                "JOIN pg_namespace n ON n.oid = c.relnamespace AND n.nspname = 'public' "
                "CROSS JOIN (VALUES ('TRUNCATE'), ('TRIGGER'), ('REFERENCES')) AS p(privilege) "
                "WHERE c.relkind IN ('r', 'p') AND has_table_privilege(current_user, c.oid, p.privilege) "
                "ORDER BY 1, 2"))).all()
            can_create = (await conn.execute(text(
                "SELECT has_schema_privilege(current_user, 'public', 'CREATE')"))).scalar()
    finally:
        await engine.dispose()
    assert tables > 100, f"expected the migrated schema, found {tables} public tables"
    assert not held, f"the editions' role holds {len(held)} privileges it must not, e.g. {held[:5]}"
    assert not can_create, "the editions' role can create tables in public, and would own them"
