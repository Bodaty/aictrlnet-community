"""The event bus stops, and says what it didn't deliver.

Fix-queue row of 7 Dec 2026: no shutdown called `event_bus.stop()`, and no test stopped the bus it
started. An event published after the shutdown drain stayed queued, and the processor was destroyed
pending with its loop ("Task was destroyed but it is pending!"), so the event was lost without a word.
`close` delivers what was published, stops the processor, and reports as dropped what it couldn't
deliver and anything published after it.
"""
import asyncio
import logging

import pytest

from events.event_bus import EventBus


@pytest.mark.asyncio
async def test_close_delivers_what_was_published_then_stops_the_processor():
    bus, seen = EventBus(), []

    async def handler(event_name, data):
        await asyncio.sleep(0.02)
        seen.append(data)

    bus.subscribe("x", handler)
    await bus.start()
    task = bus._task
    for n in range(3):
        await bus.publish("x", {"n": n})
    assert await bus.close(timeout=5)
    assert seen == [{"n": 0}, {"n": 1}, {"n": 2}]
    assert task.done()


@pytest.mark.asyncio
async def test_an_event_published_after_close_is_reported_as_dropped(caplog):
    bus, seen = EventBus(), []
    bus.subscribe("x", lambda event_name, data: seen.append(data))
    await bus.start()
    await bus.close(timeout=5)
    with caplog.at_level(logging.WARNING, logger="events.event_bus"):
        await bus.publish("x", {"late": True})
    assert bus._dropped_event_count == 1
    assert "x" in caplog.text and "closed" in caplog.text
    assert bus._event_queue.empty() and seen == []


@pytest.mark.asyncio
async def test_events_close_could_not_deliver_are_reported_as_dropped(caplog):
    bus = EventBus()

    async def stuck(event_name, data):
        await asyncio.Event().wait()

    bus.subscribe("x", stuck)
    await bus.start()
    await bus.publish("x", {"n": 1})
    await bus.publish("x", {"n": 2})
    with caplog.at_level(logging.WARNING, logger="events.event_bus"):
        assert await bus.close(timeout=0.2) is False
    # The first is cut off mid-dispatch, the second never left the queue: neither was delivered.
    assert bus._dropped_event_count == 2
    assert "not delivered" in caplog.text
    assert bus._task is None or bus._task.done()


@pytest.mark.asyncio
async def test_a_closed_bus_that_starts_again_delivers_again():
    bus, seen = EventBus(), []
    bus.subscribe("x", lambda event_name, data: seen.append(data))
    await bus.start()
    await bus.close(timeout=5)
    await bus.start()
    try:
        await bus.publish("x", {"again": True})
        assert await bus.drain(timeout=5)
        assert seen == [{"again": True}]
    finally:
        await bus.stop()


def test_stop_on_a_new_loop_lets_go_of_a_processor_whose_loop_has_closed():
    bus, seen = EventBus(), []
    bus.subscribe("x", lambda event_name, data: seen.append(data))
    old = asyncio.new_event_loop()
    old.run_until_complete(bus.start())
    old_task = bus._task
    # The loop ends with its processor still pending, as a test's loop did. That processor and
    # its Queue.get child can only be destroyed at garbage collection, so the two "Task was
    # destroyed but it is pending!" lines at the end of the unit run are this test's condition,
    # not a leak.
    old.close()

    new = asyncio.new_event_loop()
    try:
        new.run_until_complete(bus.stop())
        assert bus._task is None

        async def deliver():
            await bus.start()
            await bus.publish("x", {"n": 1})
            assert await bus.drain(timeout=5)
            await bus.stop()

        new.run_until_complete(deliver())
        assert seen == [{"n": 1}]
    finally:
        new.close()
    del old_task
