"""The seed accounts and the passwords this repo publishes, and the one way a person's password is hashed.

The seeds, README and test fixtures give dev@aictrlnet.com, admin@aictrlnet.com and test@example.com
known passwords, and the practice tutorials give their logins dev@'s. On a deployment those are a
published credential: hosted production had dev@ active as a superuser from 16 Mar to 17 Dec 2026,
created by a seed job that ran as development (fix-queue, 17 Dec). The seeds refuse to create them
outside development (scripts/seed_profile.py, 27 Nov); here the API refuses to set one, and
core.seed_account_check says at startup when one is still there.

"Deployment" follows core.config's fail-safe rule: anything but an explicitly development environment.
"""

from typing import Optional

from fastapi import HTTPException, status

KNOWN_SEED_EMAILS = (
    "admin@aictrlnet.com",
    "dev@aictrlnet.com",
    "test@example.com",
    "staff1@example.com",   # scripts/care_gaps/seed_synthetic_panel.py --staff
    "staff2@example.com",
)

PUBLISHED_PASSWORDS = frozenset({
    "testpass123",   # dev@, test@, the tutorial and synthetic-practice logins
    "admin123",      # admin@
    "dev-password",  # the dev token's account before 2 Jul 2026
})


def is_deployment(settings=None) -> bool:
    """True unless the environment explicitly declares itself a development one."""
    from core.config import exposes_interactive_docs, get_settings

    return not exposes_interactive_docs(settings if settings is not None else get_settings())


def refuse_published_password(password: Optional[str], settings=None) -> None:
    """422 when a deployment is asked to set a password this repo publishes."""
    if password in PUBLISHED_PASSWORDS and is_deployment(settings):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "published_password",
                "message": "That password is published in AICtrlNet's own code, so anyone could "
                           "sign in with it. Choose another.",
            },
        )


async def hash_user_password(password: str, settings=None) -> str:
    """Hash a password a person chose, after refusing a published one on a deployment.

    Every place that sets a user's password calls this, not get_password_hash directly
    (tests/unit/test_published_credentials.py holds that)."""
    from core.security import get_password_hash_async

    refuse_published_password(password, settings)
    return await get_password_hash_async(password)
