"""The scheduled outbound pass: it sends due webhooks of every kind each tick, and ends stranded runs
every 15 minutes, so a run whose worker was killed waits at most about 2 h 15 m, not for a cold start.
"""
import pytest

from services import outbound_webhooks

pytestmark = pytest.mark.asyncio


@pytest.fixture
def calls(monkeypatch):
    seen = []

    async def deliver_due():
        seen.append("deliver")
        return 0

    async def end_stranded_runs():
        seen.append("sweep")
        return 0

    clock = {"now": 1000.0}
    monkeypatch.setattr(outbound_webhooks, "deliver_due", deliver_due)
    monkeypatch.setattr(outbound_webhooks, "_end_stranded_runs", end_stranded_runs)
    monkeypatch.setattr(outbound_webhooks, "_monotonic", lambda: clock["now"])
    monkeypatch.setattr(outbound_webhooks, "_last_sweep", None)
    return seen, clock


async def test_each_tick_sends_and_the_sweep_runs_every_fifteen_minutes(calls):
    seen, clock = calls
    await outbound_webhooks.tick()
    clock["now"] += 60
    await outbound_webhooks.tick()
    clock["now"] += outbound_webhooks.STRANDED_SWEEP_EVERY_SECONDS
    await outbound_webhooks.tick()

    assert seen == ["deliver", "sweep", "deliver", "deliver", "sweep"]
    assert outbound_webhooks.STRANDED_SWEEP_EVERY_SECONDS == 15 * 60


async def test_a_failing_part_does_not_stop_the_others(calls, monkeypatch):
    seen, _ = calls

    async def broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(outbound_webhooks, "deliver_due", broken)
    await outbound_webhooks.tick()
    assert seen == ["sweep"]


async def test_the_scheduler_handler_takes_the_schedule_data(calls):
    seen, _ = calls
    await outbound_webhooks.scheduled_tick({"schedule_id": "x"})
    assert seen == ["deliver", "sweep"]
