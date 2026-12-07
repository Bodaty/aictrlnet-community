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


async def stop_at_shutdown(timeout: float) -> List[str]:
    """Cancel the registered tasks a stopping worker leaves unfinished, and wait up to ``timeout``
    seconds for them to end; returns their names.

    Cancelling lets each one record how it ended (a workflow run ends FAILED, saying it was
    stopped) before the database closes, instead of staying RUNNING with no process driving it. A
    run whose worker is killed outright never gets here; the startup sweep
    (`services.workflow_execution.end_stranded_runs`) ends those.
    """
    loop = asyncio.get_running_loop()
    left = [t for t in pending() if t.get_loop() is loop]
    if not left:
        return []
    names = sorted(t.get_name() for t in left)
    logger.warning("Shutting down with %d background task(s) still running; stopping them: %s",
                   len(left), names)
    for task in left:
        task.cancel()
    _, still = await asyncio.wait(left, timeout=timeout)
    if still:
        logger.warning("%d background task(s) did not stop within %s s: %s",
                       len(still), timeout, sorted(t.get_name() for t in still))
    return names
