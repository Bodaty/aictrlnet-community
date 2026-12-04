"""At startup: can the role the app connects as get past row-level security?

Tenant isolation rests on Postgres row-level security, and three kinds of role are exempt from it: a
superuser, a role with BYPASSRLS, and the owner of a table (for any table whose RLS is enabled but not
FORCEd). On 3 Dec 2026 every deployment connected as one of them: self-hosted as the image's superuser,
hosted as the owner of every table, and the dev and gate stacks as `app`, which ran the migrations and
so owned what they created. The app is meant to connect as a role that is none of these, with
migrations and seeds on a separate owner connection (core.config: MIGRATION_DATABASE_URL).

This logs CRITICAL, naming what the role can do, whenever it can bypass RLS. With
AICTRLNET_REQUIRE_RLS_ROLE=true it refuses to start instead; that is switched on per deployment once
the deployment has converted, so an unconverted one keeps running and says why it shouldn't.
"""
import logging
import os
from dataclasses import dataclass
from typing import List

logger = logging.getLogger(__name__)

ROLE_QUERY = """
SELECT current_user,
       r.rolsuper,
       r.rolbypassrls,
       (SELECT count(*) FROM pg_tables t WHERE t.schemaname = 'public' AND t.tableowner = current_user)
FROM pg_roles r
WHERE r.rolname = current_user
"""


class DatabaseRoleBypassesRLS(RuntimeError):
    """The app's database role can get past row-level security, and the deployment requires it can't."""


@dataclass
class RoleReport:
    role: str
    superuser: bool
    bypass_rls: bool
    owned_tables: int

    def reasons(self) -> List[str]:
        found = []
        if self.superuser:
            found.append("is a superuser")
        if self.bypass_rls:
            found.append("has BYPASSRLS")
        if self.owned_tables:
            found.append(f"owns {self.owned_tables} table(s) in public, so their unforced policies skip it")
        return found


def required() -> bool:
    return os.getenv("AICTRLNET_REQUIRE_RLS_ROLE", "").strip().lower() in ("1", "true", "yes")


def judge(report: RoleReport) -> None:
    """Log what the role can bypass; raise when the deployment requires it can't."""
    reasons = report.reasons()
    if not reasons:
        logger.info("[db-role] the app connects as %s: no superuser, no BYPASSRLS, owns no table",
                    report.role)
        return
    message = (f"[db-role] the app connects as {report.role!r}, which {', '.join(reasons)}: "
               "row-level security does not isolate tenants for it. Connect the app as a "
               "NOSUPERUSER NOBYPASSRLS role that owns no table, and run migrations as the owner "
               "(POSTGRES_MIGRATION_USER).")
    logger.critical(message)
    if required():
        raise DatabaseRoleBypassesRLS(message)


async def check_app_db_role() -> None:
    """Run at application startup, before serving."""
    from sqlalchemy import text

    from core.database import get_engine

    try:
        async with get_engine().connect() as conn:
            row = (await conn.execute(text(ROLE_QUERY))).one()
    except Exception as e:
        # Unknown is not safe: a deployment that requires the check refuses; others say so and go on.
        message = f"[db-role] could not read the app's database role ({type(e).__name__})"
        if required():
            raise DatabaseRoleBypassesRLS(message) from e
        logger.warning(message)
        return
    judge(RoleReport(role=row[0], superuser=bool(row[1]), bypass_rls=bool(row[2]), owned_tables=int(row[3])))
