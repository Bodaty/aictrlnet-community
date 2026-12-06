"""Comparing datetimes read from rows with now, whichever way the column stores them.

A column a migration created as timestamptz is read back timezone-aware; one created as timestamp is
read back naive, holding UTC. Python raises TypeError on a comparison or subtraction that mixes the
two, so code that compares a row's datetime with now in Python puts both in UTC first. A filter in
SQL needs none of this: Postgres compares the values itself.
"""
from datetime import datetime, timezone
from typing import Optional


def as_utc(value: Optional[datetime]) -> Optional[datetime]:
    """``value`` as an aware UTC datetime. A naive value is read as UTC, as every stack stores it."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def utc_now() -> datetime:
    """Now, aware, in UTC."""
    return datetime.now(timezone.utc)
