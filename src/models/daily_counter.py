"""Per-tenant daily counters, shared by every instance (G96).

Limits that must hold across instances (a tenant's daily AI spend, checks per
sender per day) count here, in Postgres: hosted runs no Redis, and a counter
kept in a cache that never connected would count nothing. One row per tenant,
counter key and UTC day; core/daily_counters.py bumps it in one statement.
"""

from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import Date, DateTime, Numeric, PrimaryKeyConstraint, String, func
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, TenantMixin


class DailyCounter(Base, TenantMixin):
    __tablename__ = "daily_counters"
    __table_args__ = (PrimaryKeyConstraint("tenant_id", "counter_key", "day", name="pk_daily_counters"),)

    counter_key: Mapped[str] = mapped_column(String(200), nullable=False)
    day: Mapped[date] = mapped_column(Date, nullable=False)
    value: Mapped[Decimal] = mapped_column(Numeric(18, 6), nullable=False, default=0, server_default="0")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False,
                                                 server_default=func.now(), onupdate=func.now())
