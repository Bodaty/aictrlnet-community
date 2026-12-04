"""The startup check names every way the app's database role can get past row-level security."""
import logging

import pytest

from core import db_role_check
from core.db_role_check import DatabaseRoleBypassesRLS, RoleReport, judge


@pytest.mark.parametrize("report, phrase", [
    (RoleReport("aictrlnet", superuser=True, bypass_rls=True, owned_tables=343), "is a superuser"),
    (RoleReport("svc", superuser=False, bypass_rls=True, owned_tables=0), "has BYPASSRLS"),
    (RoleReport("postgres", superuser=False, bypass_rls=False, owned_tables=343), "owns 343 table(s)"),
])
def test_a_role_that_can_bypass_rls_is_critical(report, phrase, caplog, monkeypatch):
    monkeypatch.delenv("AICTRLNET_REQUIRE_RLS_ROLE", raising=False)
    with caplog.at_level(logging.INFO, logger="core.db_role_check"):
        judge(report)
    critical = [r for r in caplog.records if r.levelno == logging.CRITICAL]
    assert len(critical) == 1 and phrase in critical[0].getMessage()
    assert report.role in critical[0].getMessage()


def test_a_role_rls_applies_to_is_reported_and_passes(caplog, monkeypatch):
    monkeypatch.delenv("AICTRLNET_REQUIRE_RLS_ROLE", raising=False)
    with caplog.at_level(logging.INFO, logger="core.db_role_check"):
        judge(RoleReport("aictrlnet_app", superuser=False, bypass_rls=False, owned_tables=0))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert "aictrlnet_app" in caplog.text


@pytest.mark.parametrize("value", ["true", "1", "TRUE"])
def test_a_deployment_that_requires_it_refuses_to_start(value, monkeypatch):
    monkeypatch.setenv("AICTRLNET_REQUIRE_RLS_ROLE", value)
    with pytest.raises(DatabaseRoleBypassesRLS, match="owns 2 table"):
        judge(RoleReport("app", superuser=False, bypass_rls=False, owned_tables=2))
    judge(RoleReport("aictrlnet_app", superuser=False, bypass_rls=False, owned_tables=0))  # passes


class _Unreachable:
    def connect(self):
        raise ConnectionRefusedError("no database")


@pytest.mark.asyncio
async def test_an_unreadable_role_warns_or_refuses_when_required(monkeypatch, caplog):
    import core.database

    monkeypatch.setattr(core.database, "get_engine", lambda: _Unreachable())
    monkeypatch.delenv("AICTRLNET_REQUIRE_RLS_ROLE", raising=False)
    with caplog.at_level(logging.WARNING, logger="core.db_role_check"):
        await db_role_check.check_app_db_role()
    assert "could not read" in caplog.text
    monkeypatch.setenv("AICTRLNET_REQUIRE_RLS_ROLE", "true")
    with pytest.raises(DatabaseRoleBypassesRLS, match="could not read"):
        await db_role_check.check_app_db_role()


def test_the_owner_connection_falls_back_to_the_app_s_and_is_used_only_when_asked(monkeypatch):
    from core.config import Settings

    for var in ("MIGRATION_SQLALCHEMY_DATABASE_URI", "SQLALCHEMY_DATABASE_URI", "AICTRLNET_DB_AS_OWNER",
                "POSTGRES_MIGRATION_USER", "POSTGRES_MIGRATION_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    plain = Settings(POSTGRES_USER="app", POSTGRES_PASSWORD="pw", POSTGRES_SERVER="db", POSTGRES_DB="d")
    assert plain.MIGRATION_DATABASE_URL == str(plain.DATABASE_URL)

    split = Settings(POSTGRES_USER="app", POSTGRES_PASSWORD="pw", POSTGRES_SERVER="db", POSTGRES_DB="d",
                     POSTGRES_MIGRATION_USER="postgres", POSTGRES_MIGRATION_PASSWORD="ownerpw")
    assert "app:pw@db" in str(split.DATABASE_URL)
    assert "postgres:ownerpw@db" in split.MIGRATION_DATABASE_URL
    monkeypatch.setenv("AICTRLNET_DB_AS_OWNER", "1")  # a seed
    assert "postgres:ownerpw@db" in str(split.DATABASE_URL)
    assert "app:pw@db" in str(plain.DATABASE_URL)  # no owner connection set: the flag changes nothing

    monkeypatch.setenv("MIGRATION_SQLALCHEMY_DATABASE_URI", "postgresql+asyncpg://postgres@/d?host=/cloudsql/x")
    assert split.MIGRATION_DATABASE_URL.endswith("/cloudsql/x")
