"""At startup: is a known seed account active, or does a published password still open an account?

Hosted production had dev@aictrlnet.com active as a superuser from 16 Mar to 17 Dec 2026, with the
password the seeds publish; it was signed in to with it on 25 Nov, and nothing at startup said so.

On a deployment (anything but an explicitly development environment, core.published_credentials) this
logs CRITICAL for each active account in KNOWN_SEED_EMAILS. With AICTRLNET_REFUSE_SEED_ACCOUNTS=true it
refuses to start instead; that is switched on per deployment once its accounts are dealt with, as
AICTRLNET_REQUIRE_RLS_ROLE is (core.db_role_check), so a deployment with one keeps running and says why
it shouldn't. Removing or deactivating an account is the deployment owner's call; this never writes.

A second pass, in the background so startup doesn't wait on bcrypt, checks every active account's
password hash against PUBLISHED_PASSWORDS (the tutorials copy dev@'s hash onto other logins) and logs
CRITICAL naming the user ids it opens.
"""
import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from sqlalchemy import text

from core.published_credentials import KNOWN_SEED_EMAILS, PUBLISHED_PASSWORDS, is_deployment

logger = logging.getLogger(__name__)

SEED_ACCOUNTS_QUERY = """
SELECT id, email, is_superuser FROM users
WHERE is_active AND lower(email) = ANY(:emails)
ORDER BY email
"""

ACTIVE_HASHES_QUERY = "SELECT id, hashed_password FROM users WHERE is_active"


class SeedAccountsActive(RuntimeError):
    """A known seed account is active on a deployment that requires none is."""


@dataclass(frozen=True)
class SeedAccount:
    id: str
    email: str
    is_superuser: bool


def required() -> bool:
    return os.getenv("AICTRLNET_REFUSE_SEED_ACCOUNTS", "").strip().lower() in ("1", "true", "yes")


def judge_seed_accounts(accounts: Sequence[SeedAccount], settings=None) -> None:
    """Log each active seed account on a deployment; raise when the deployment requires none."""
    if not is_deployment(settings):
        return
    if not accounts:
        logger.info("[seed-accounts] no known seed account is active")
        return
    named = ", ".join(f"{a.email} ({'superuser' if a.is_superuser else 'user'}, id {a.id})"
                      for a in accounts)
    message = (f"[seed-accounts] known seed account(s) active on this deployment: {named}. Their "
               "passwords are published in AICtrlNet's code; deactivate or remove them "
               "(AICTRLNET_REFUSE_SEED_ACCOUNTS=true refuses to start while any is active).")
    logger.critical(message)
    if required():
        raise SeedAccountsActive(message)


def users_opened_by_published_passwords(rows: Iterable[Tuple[str, Optional[str]]]) -> List[str]:
    """The ids, sorted, of the rows whose hash a published password verifies. Each distinct hash is
    tried once (copied hashes share one)."""
    from core.security import verify_password

    by_hash = {}
    for user_id, hashed in rows:
        if hashed:
            by_hash.setdefault(hashed, []).append(str(user_id))
    opened = []
    for hashed, ids in by_hash.items():
        for password in PUBLISHED_PASSWORDS:
            try:
                if verify_password(password, hashed):
                    opened.extend(ids)
                    break
            except Exception:  # noqa: BLE001 - not a hash we can read (seed@'s placeholder): opens nothing
                break
    return sorted(opened)


def judge_published_passwords(user_ids: Sequence[str], settings=None) -> None:
    if not is_deployment(settings) or not user_ids:
        return
    logger.critical(
        "[seed-accounts] %d active account(s) sign in with a published password: %s. Reset their "
        "passwords or deactivate them.", len(user_ids), ", ".join(user_ids))


async def _admin_rows(statement, params: Optional[dict] = None):
    from core.database import get_session_maker

    async with get_session_maker()() as db:
        db.info["is_admin"] = True  # every tenant's users, read only
        return (await db.execute(statement, params or {})).all()


async def check_seed_accounts(settings=None) -> None:
    """Run at application startup, before serving."""
    if not is_deployment(settings):
        return
    try:
        rows = await _admin_rows(text(SEED_ACCOUNTS_QUERY), {"emails": list(KNOWN_SEED_EMAILS)})
    except Exception as e:
        # Unknown is not safe: a deployment that requires the check refuses; others say so and go on.
        message = f"[seed-accounts] could not read the users table ({type(e).__name__})"
        if required():
            raise SeedAccountsActive(message) from e
        logger.warning(message)
        return
    judge_seed_accounts([SeedAccount(id=str(r[0]), email=r[1], is_superuser=bool(r[2])) for r in rows],
                        settings)


async def scan_published_passwords(settings=None) -> None:
    """The background pass: every active account's hash against the published passwords."""
    if not is_deployment(settings):
        return
    try:
        rows = await _admin_rows(text(ACTIVE_HASHES_QUERY))
        opened = await asyncio.to_thread(users_opened_by_published_passwords, [(r[0], r[1]) for r in rows])
    except Exception as e:  # noqa: BLE001 - a scan that can't run says so; it never stops the app
        logger.warning("[seed-accounts] could not scan password hashes (%s)", type(e).__name__)
        return
    judge_published_passwords(opened, settings)


async def check_at_startup(settings=None) -> None:
    """The startup hook every edition calls once the database is ready: the account check now (it may
    refuse to start), the password scan in the background."""
    await check_seed_accounts(settings)
    if is_deployment(settings):
        from core.background_tasks import spawn

        spawn(scan_published_passwords(settings), name="seed-accounts-scan")
