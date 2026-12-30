"""A deactivated account gets no session by any path, and a token it holds signs nothing in.

Raised by the automated security review of the cross-tenant deactivate (G208, 29 Dec 2026): bumping
token_version ends the tokens an account holds, but
- get_current_user (core.security) never read is_active, so a route depending on it alone accepted
  a deactivated account's token that still carried the current token_version;
- an MFA sign-in begun before the deactivation finished after it, minting a token with the new
  token_version (POST /auth/mfa/verify and /auth/mfa/enroll/complete);
- a social login (Business oauth2_login) minted a token for an existing account without reading
  is_active (pinned in editions/business/tests/unit/test_a_social_login_refuses_an_inactive_account.py).
Password login, refresh and API keys already refused an inactive account.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

USER_ID = "00000000-0000-4000-8000-00000000abcd"


def _user(active):
    return SimpleNamespace(id=USER_ID, email="seed@synthetic-practice.com", is_active=active,
                           is_superuser=False, tenant_id="default-tenant", token_version=2,
                           last_login_at=None)


def _db(user):
    db = MagicMock()
    db.execute = AsyncMock(return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=user)))
    db.commit = AsyncMock()
    return db


def _request():
    return Request({"type": "http", "method": "GET", "path": "/", "headers": [], "query_string": b"",
                    "state": {}})


def _current(user):
    from core.security import create_access_token, get_current_user

    token = create_access_token({"sub": USER_ID, "tenant_id": "default-tenant", "token_version": 2})
    return asyncio.run(get_current_user(_request(), token=token, db=_db(user)))


def test_a_current_token_of_an_inactive_account_is_refused():
    with pytest.raises(HTTPException) as refused:
        _current(_user(active=False))
    assert (refused.value.status_code, refused.value.detail) == (400, "Inactive user")


def test_a_current_token_of_an_active_account_still_signs_in():
    assert _current(_user(active=True)).id == USER_ID


@pytest.fixture
def mfa(monkeypatch):
    """The MFA endpoints with the challenge store, throttle and tenant binding stubbed."""
    from api.v1.endpoints import auth

    state = SimpleNamespace(user=None, minted=[], consumed=[])

    async def allow(*_a, **_k):
        return None

    async def challenge(_kind, _token):
        return {"user_id": USER_ID}

    async def consume(kind, token):
        state.consumed.append(kind)
        return True

    class _Mfa:
        def __init__(self, _db):
            pass

        async def verify_mfa_code(self, *_a):
            return {"valid": True}

        async def complete_mfa_enrollment(self, *_a):
            return {"backup_codes": []}

        async def get_user(self, _id):
            return state.user

    monkeypatch.setattr(auth, "enforce_rate_limit", allow)
    monkeypatch.setattr(auth, "_bind_tenant", allow)
    monkeypatch.setattr(auth, "tenant_of_user", AsyncMock(return_value="default-tenant"))
    monkeypatch.setattr(auth.auth_challenges, "get", challenge)
    monkeypatch.setattr(auth.auth_challenges, "consume", consume)
    monkeypatch.setattr(auth, "_forced_enrollment_session", AsyncMock(return_value={"user_id": USER_ID}))
    monkeypatch.setattr(auth, "MFAService", _Mfa)
    monkeypatch.setattr(auth, "create_access_token", lambda **kw: state.minted.append(kw) or "jwt")
    return auth, state


@pytest.mark.parametrize("endpoint", ["verify_mfa_login", "complete_forced_mfa_enrollment"])
def test_an_mfa_sign_in_cannot_finish_once_the_account_is_deactivated(mfa, endpoint):
    auth, state = mfa
    state.user = _user(active=False)
    request = SimpleNamespace(session_token="s", code="123456")

    with pytest.raises(HTTPException) as refused:
        asyncio.run(getattr(auth, endpoint)(request, db=_db(state.user)))

    assert refused.value.status_code == 401
    assert state.minted == []

