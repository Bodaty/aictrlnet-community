"""A change to a workflow's run-as owner: who did what, to whom (migration hb1ow2nr3ev4)."""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, String, text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base

ACTIONS = ("requested", "accepted", "declined", "cancelled", "cleared")


class WorkflowOwnerEvent(Base):
    __tablename__ = "workflow_owner_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    tenant_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True,
                                           server_default=text("'default-tenant'"))
    workflow_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    from_user_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    to_user_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    actor_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    batch_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    solution_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.utcnow,
                                                 server_default=text("now()"))
