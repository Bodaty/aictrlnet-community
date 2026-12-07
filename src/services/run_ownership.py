"""Which process drives a workflow run, and whether it is still driving it.

A run records the process that drives it (``driven_by``) when it is created, started or resumed.
While the run's own task drives it, a beat inside that task renews the run's ``heartbeat_at`` every
``HEARTBEAT_SECONDS``; the task stops the beat however it ends (it completes, fails, raises, pauses
for a person, is handed to another driver, or is stopped). The stranded-run sweep
(``services.workflow_execution.end_stranded_runs``) ends a RUNNING run only when its heartbeat is
older than ``RUN_LEASE_SECONDS``: when the process that drove it is gone (killed outright, an
instance removed), or when its task ended without writing its end. A run a live task drives is
never ended, however long its step takes or waits (fix-queue row of 7 Dec 2026: the sweep used to
end any run with no write for 2 h, including runs another live worker was driving).

A run created and not yet started has no task to beat for it; its claim is its heartbeat, and the
sweep gives it the 2 h it gave every idle run before drivers were recorded.
"""
import asyncio
import logging
import os
import socket
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

from sqlalchemy import text

from core.database import get_session_maker

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 30
# Twenty missed beats: longer than any pause a live process's event loop should take, short enough
# that a dead worker's runs end soon after.
RUN_LEASE_SECONDS = 600

_driver = None  # (pid, id): a forked worker gets its own id


def driver_id() -> str:
    """This process's id as a run's driver: host, pid and a random part, so a restarted process
    with a reused pid is a different driver."""
    global _driver
    pid = os.getpid()
    if _driver is None or _driver[0] != pid:
        _driver = (pid, f"{socket.gethostname()[:64]}:{pid}:{uuid.uuid4().hex[:12]}")
    return _driver[1]


def claim() -> dict:
    """The column values that record this process as a run's driver."""
    return {"driven_by": driver_id(), "heartbeat_at": datetime.utcnow()}


async def beat(execution_id) -> bool:
    """Renew the heartbeat of a RUNNING run this process drives; whether it was renewed."""
    async with get_session_maker()() as db:
        db.info["is_admin"] = True
        result = await db.execute(text(
            "UPDATE workflow_executions SET heartbeat_at = (now() at time zone 'utc') "
            "WHERE id = CAST(:id AS uuid) AND driven_by = :me AND status::text = 'running'"
        ), {"id": str(execution_id), "me": driver_id()})
        await db.commit()
        return result.rowcount > 0


async def _beat_while_running(execution_id) -> None:
    while True:
        await asyncio.sleep(HEARTBEAT_SECONDS)
        try:
            await beat(execution_id)
        except Exception as e:  # noqa: BLE001 - the next beat retries; the lease outlasts many
            logger.warning("Heartbeat of run %s failed (%s); retrying", execution_id, type(e).__name__)


@asynccontextmanager
async def driving(execution_id):
    """Beat for the run while the block drives it, and stop beating however the block ends."""
    beating = asyncio.create_task(_beat_while_running(execution_id),
                                  name=f"workflow-run-heartbeat-{execution_id}")
    try:
        yield
    finally:
        beating.cancel()
        await asyncio.gather(beating, return_exceptions=True)
