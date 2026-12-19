"""GET /api/v1/users/{id} returns the stored full name.

It returned only `name` (full name, else username, else the email's local part), and the edit-user
dialog reads `full_name`, so the dialog opened with Full Name empty for every user (seen on hosted
for admin@aictrlnet.com, 17 Dec 2026) and could not be saved without retyping it.
"""

import asyncio
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from api.v1.endpoints.users import get_user


def _user(**overrides):
    values = dict(id=uuid.uuid4(), email="admin@aictrlnet.com", username="admin",
                  full_name="System Administrator", edition="enterprise", is_active=True,
                  is_superuser=True, created_at=datetime.now(timezone.utc), last_login_at=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def _get(user):
    db = MagicMock()
    db.execute = AsyncMock(return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=user)))
    return asyncio.run(get_user(user_id=str(user.id), db=db, current_user={}, _=None))


def test_the_response_carries_the_stored_full_name():
    body = _get(_user())
    assert body["full_name"] == "System Administrator"
    assert body["name"] == "System Administrator"


def test_a_user_without_a_full_name_gets_none_not_the_username():
    body = _get(_user(full_name=None))
    assert body["full_name"] is None
    assert body["name"] == "admin"
