"""One submission to a workflow's public entry point (G105).

The row holds no content: the text, image and reply address go into the run's
input only, and are purged with the run's content 24 h later unless the person
opted to share. What stays is the salted sender hash, the hash of the result
token, the status and the verdict (``result``: verdict, consensus, reasons,
what to do, and each vote's option and confidence).
"""

import uuid
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, JSON, String, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, TenantMixin


class PublicSubmission(Base, TenantMixin):
    __tablename__ = "public_submissions"
    __table_args__ = (
        UniqueConstraint("result_token_hash", name="uq_public_submissions_result_token_hash"),
        UniqueConstraint("tenant_id", "source_message_hash", name="uq_public_submissions_tenant_source_message"),
        Index("ix_public_submissions_tenant_content_key", "tenant_id", "content_key"),
    )

    id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    entry_slug: Mapped[str] = mapped_column(String(50), nullable=False)
    workflow_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    execution_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("workflow_executions.id", ondelete="SET NULL"), nullable=True
    )
    channel: Mapped[str] = mapped_column(String(10), nullable=False)
    sender_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    result_token_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending", server_default="pending")
    result: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    share_opt_in: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
    feedback: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    staged_file_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    content_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    source_message_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    content_key: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    verdict_reused: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
