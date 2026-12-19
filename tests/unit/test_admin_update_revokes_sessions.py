"""An administrator's password reset or deactivation ends the user's sessions.

PUT /api/v1/users/{id} set a new password (User Management's Reset Password) without bumping
`token_version`, so tokens issued before the reset, including any opened with the old password,
stayed valid; the self-service reset and change both bump it (auth.py). Raised by the automated
security review of the user-management fix, 17 Dec 2026.
"""

import asyncio
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from api.v1.endpoints.users import update_user
from schemas.user import UserUpdate


def _user(**overrides):
    values = dict(id=uuid.uuid4(), email="staff@example.com", username="staff", full_name="Staff",
                  edition="enterprise", is_active=True, is_superuser=False, token_version=3,
                  hashed_password="old", password_reset_token="pending-link",
                  password_reset_expires=datetime.now(timezone.utc), created_at=None, last_login_at=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def _update(user, **fields):
    db = MagicMock()
    db.execute = AsyncMock(return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=user)))
    db.commit = AsyncMock()
    db.refresh = AsyncMock()
    asyncio.run(update_user(user_id=str(user.id), user_data=UserUpdate(**fields), db=db,
                            current_user={"edition": "enterprise"}, _=None))
    return user


def test_a_reset_password_revokes_every_token_and_any_reset_link():
    user = _update(_user(), password="Fresh-staff-pass-17")
    assert user.hashed_password != "old"
    assert user.token_version == 4
    assert user.password_reset_token is None and user.password_reset_expires is None


def test_deactivating_revokes_every_token():
    assert _update(_user(), is_active=False).token_version == 4


def test_other_edits_keep_sessions():
    assert _update(_user(), full_name="Staff Member").token_version == 3
    assert _update(_user(is_active=False), is_active=True).token_version == 3
