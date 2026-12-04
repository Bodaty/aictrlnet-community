"""Background tasks the app starts and does not wait for, in one registry.

A task the app spawns and leaves running (a workflow run, a solution preview)
must be findable afterwards: by a test that has to drain its own work before
its teardown deletes the rows that work writes, and at shutdown. Each such task
is started with ``spawn``, which also keeps the strong reference asyncio needs
(the event loop holds tasks only weakly, so an unreferenced task can be
collected before it finishes).
"""
import asyncio
import logging
from typing import Coroutine, Iterable, List, Optional

logger = logging.getLogger(__name__)

TASKS: set = set()


def spawn(coro: Coroutine, *, name: Optional[str] = None) -> asyncio.Task:
    """Start ``coro`` as a background task and register it until it finishes."""
    task = asyncio.create_task(coro, name=name)
    TASKS.add(task)
    task.add_done_callback(TASKS.discard)
    return task


def pending() -> List[asyncio.Task]:
    """The registered tasks still running."""
    return [t for t in TASKS if not t.done()]


async def drain(tasks: Iterable[asyncio.Task], timeout: float) -> List[str]:
    """Wait up to ``timeout`` seconds for ``tasks``, then cancel and await any still running.

    Returns the names of the tasks it had to cancel.
    """
    tasks = [t for t in tasks if not t.done()]
    if not tasks:
        return []
    await asyncio.wait(tasks, timeout=timeout)
    cancelled = [t for t in tasks if not t.done()]
    for task in cancelled:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    return [t.get_name() for t in cancelled]


def report_at_shutdown() -> int:
    """Log the registered tasks a stopping worker leaves unfinished; returns how many.

    They are not cancelled here: a workflow run cut off mid-step is left as the
    process leaves it, for the run-recovery paths that already handle a worker
    that died. This makes the loss visible in the log.
    """
    left = pending()
    if left:
        logger.warning("Shutting down with %d background task(s) still running: %s",
                       len(left), sorted(t.get_name() for t in left))
    return len(left)
