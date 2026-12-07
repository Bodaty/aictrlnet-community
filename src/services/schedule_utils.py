"""Shared next_run computation for workflow schedules.

Single source of truth for the community create-schedule path and the
business scheduler's create/advance paths, so all three compute the same
fire times.
"""

import logging
from datetime import datetime, timezone as dt_timezone
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from croniter import croniter

from core.exceptions import InvalidRequest

logger = logging.getLogger(__name__)


def compute_next_run(
    cron_expression: str,
    tz_name: str = "UTC",
    base: Optional[datetime] = None,
) -> datetime:
    """Next fire time for a cron expression, returned as naive UTC — the
    shape workflow_schedules.next_run stores and the business fire-loop
    compares against utcnow().

    The cron expression is evaluated in tz_name (croniter handles DST with
    a tz-aware base). A naive base is treated as UTC. Raises InvalidRequest (a
    ValueError) for an invalid cron expression or unknown timezone, naming only
    what the caller sent; the library's reason goes to the log.
    """
    try:
        tz = ZoneInfo(tz_name or "UTC")
    except (ZoneInfoNotFoundError, KeyError, ValueError) as e:
        logger.info("Unknown timezone %r (%s)", tz_name, type(e).__name__)
        raise InvalidRequest(f"Unknown timezone '{tz_name}'") from e

    base_utc = base if base is not None else datetime.now(dt_timezone.utc)
    if base_utc.tzinfo is None:
        base_utc = base_utc.replace(tzinfo=dt_timezone.utc)

    try:
        next_fire = croniter(cron_expression, base_utc.astimezone(tz)).get_next(datetime)
    except ValueError as e:
        logger.info("Invalid cron expression %r (%s)", cron_expression, type(e).__name__)
        raise InvalidRequest(f"Invalid cron expression '{cron_expression}'") from e

    return next_fire.astimezone(dt_timezone.utc).replace(tzinfo=None)
