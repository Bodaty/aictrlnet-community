"""Short-lived sign-in challenges, shared by every instance.

An MFA sign-in or enrollment hands the client a session token and finishes in
a later request, which may reach another instance. These were kept in Redis,
and a deployment without Redis (hosted runs none) silently stored nothing, so
MFA sign-in and enrollment never worked there. A row holds only the token's
hash, the user it is for, an optional encrypted payload and an expiry. It has
no tenant column: the lookup comes before any tenant is known, and the user's
tenant is read from the user row when the challenge is used.
"""

from datetime import datetime

from sqlalchemy import Column, DateTime, String, Text

from .base import Base


class AuthChallenge(Base):
    __tablename__ = "auth_challenges"

    id = Column(String(64), primary_key=True)  # sha256 of kind + key, never the raw token
    kind = Column(String(32), nullable=False)
    user_id = Column(String(36), nullable=False, index=True)
    payload = Column(Text, nullable=True)
    expires_at = Column(DateTime, nullable=False, index=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
