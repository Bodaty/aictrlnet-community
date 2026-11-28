"""Short-lived sign-in challenges in the database (see models/auth_challenge.py).

Each call uses its own admin session and commits, independent of the request's
transaction and tenant binding: the challenge belongs to no tenant, and an
issued challenge must exist even if the request later fails.
"""

import hashlib
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import delete, select

from core.database import get_session_maker


def _id(kind: str, key: str) -> str:
    return hashlib.sha256(f"{kind}:{key}".encode()).hexdigest()


async def put(kind: str, key: str, user_id: str, ttl_seconds: int, payload: Optional[str] = None) -> None:
    """Store (or replace) the challenge for this kind and key."""
    from models.auth_challenge import AuthChallenge

    now = datetime.utcnow()
    async with get_session_maker()() as db:
        db.info["is_admin"] = True
        # Expired rows are never read; clear them as new ones arrive.
        await db.execute(delete(AuthChallenge).where(AuthChallenge.expires_at < now))
        await db.execute(delete(AuthChallenge).where(AuthChallenge.id == _id(kind, key)))
        db.add(AuthChallenge(
            id=_id(kind, key), kind=kind, user_id=str(user_id), payload=payload,
            expires_at=now + timedelta(seconds=ttl_seconds), created_at=now,
        ))
        await db.commit()


async def get(kind: str, key: str) -> Optional[dict]:
    """The live challenge's user id and payload, or None if missing or expired."""
    from models.auth_challenge import AuthChallenge

    async with get_session_maker()() as db:
        db.info["is_admin"] = True
        row = (await db.execute(select(AuthChallenge).where(
            AuthChallenge.id == _id(kind, key),
            AuthChallenge.kind == kind,
            AuthChallenge.expires_at > datetime.utcnow(),
        ))).scalar_one_or_none()
        return {"user_id": row.user_id, "payload": row.payload} if row else None


async def consume(kind: str, key: str) -> bool:
    """Delete the live challenge; True for exactly one caller, however many race."""
    from models.auth_challenge import AuthChallenge

    async with get_session_maker()() as db:
        db.info["is_admin"] = True
        deleted = (await db.execute(
            delete(AuthChallenge)
            .where(
                AuthChallenge.id == _id(kind, key),
                AuthChallenge.kind == kind,
                AuthChallenge.expires_at > datetime.utcnow(),
            )
            .returning(AuthChallenge.id)
        )).scalar_one_or_none()
        await db.commit()
        return deleted is not None
