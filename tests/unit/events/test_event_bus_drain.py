"""The event bus delivers what was published before shutdown closes the database.

A run a stopping worker ends publishes `workflow.execution.failed`; the bus only stopped when the
event loop did, after the database had closed, so the subscribers that write on it (run audit) never
could. Each lifespan now drains the bus right after stopping its runs.
"""
import asyncio

import pytest

from events.event_bus import EventBus

pytestmark = pytest.mark.asyncio


async def test_drain_returns_once_published_events_have_reached_their_subscribers():
    bus, seen = EventBus(), []

    async def slow(event_name, data):
        await asyncio.sleep(0.05)
        seen.append(data)

    bus.subscribe("workflow.execution.failed", slow)
    await bus.start()
    try:
        for n in range(3):
            await bus.publish("workflow.execution.failed", {"n": n})
        assert await bus.drain(timeout=5)
        assert seen == [{"n": 0}, {"n": 1}, {"n": 2}]
    finally:
        await bus.stop()


async def test_drain_gives_up_at_its_timeout():
    bus = EventBus()

    async def stuck(event_name, data):
        await asyncio.Event().wait()

    bus.subscribe("x", stuck)
    await bus.start()
    try:
        await bus.publish("x", {})
        assert await bus.drain(timeout=0.2) is False
    finally:
        await bus.stop()


async def test_drain_of_a_bus_that_never_started_does_not_wait():
    assert await EventBus().drain(timeout=5)
