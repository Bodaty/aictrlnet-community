"""core.background_tasks keeps every task the app leaves running where a drain can find it."""
import asyncio

import pytest

from core import background_tasks

pytestmark = pytest.mark.asyncio


async def test_a_spawned_task_is_registered_until_it_finishes():
    release = asyncio.Event()
    task = background_tasks.spawn(release.wait(), name="held")
    assert task in background_tasks.TASKS and task in background_tasks.pending()
    release.set()
    await task
    await asyncio.sleep(0)
    assert task not in background_tasks.TASKS


async def test_drain_waits_for_a_task_that_finishes_and_cancels_one_that_does_not():
    quick = background_tasks.spawn(asyncio.sleep(0.01), name="quick")
    stuck = background_tasks.spawn(asyncio.Event().wait(), name="stuck")

    cancelled = await background_tasks.drain([quick, stuck], timeout=0.2)

    assert cancelled == ["stuck"]
    assert quick.done() and not quick.cancelled()
    assert stuck.cancelled()
    assert background_tasks.pending() == []


async def test_shutdown_reports_what_is_left_running():
    stuck = background_tasks.spawn(asyncio.Event().wait(), name="left-running")
    try:
        assert background_tasks.report_at_shutdown() == 1
    finally:
        await background_tasks.drain([stuck], timeout=0)
    assert background_tasks.report_at_shutdown() == 0
