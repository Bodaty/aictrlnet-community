"""The per-connection request ceiling (core/request_ceiling.py).

A vendor that counts every call and blocks the rest of the minute once over
must never see the (N+1)th request inside a rolling minute. Time is a fake
clock here, so a wait is asserted, not taken.
"""

import httpx
import pytest

from core.request_ceiling import (
    WINDOW_SECONDS,
    RequestCeiling,
    ceiling_for,
    request_hook,
    reset_ceilings,
)


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def clock(self):
        return self.now

    async def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def _fresh():
    reset_ceilings()
    yield
    reset_ceilings()


@pytest.mark.asyncio
async def test_the_requests_inside_the_limit_go_at_once():
    t = FakeTime()
    ceiling = RequestCeiling(3, clock=t.clock, sleep=t.sleep)
    for _ in range(3):
        await ceiling.acquire()
    assert t.slept == []


@pytest.mark.asyncio
async def test_one_over_the_limit_waits_for_the_oldest_to_leave_the_window():
    t = FakeTime()
    ceiling = RequestCeiling(2, clock=t.clock, sleep=t.sleep)
    await ceiling.acquire()
    t.now += 10
    await ceiling.acquire()
    t.now += 5
    await ceiling.acquire()
    # The first request left the window 60 s after it was sent: 45 s from here.
    assert t.slept == [WINDOW_SECONDS - 15]


@pytest.mark.asyncio
async def test_a_minute_never_holds_more_than_the_limit():
    t = FakeTime()
    ceiling = RequestCeiling(5, clock=t.clock, sleep=t.sleep)
    sent = []
    for _ in range(23):
        await ceiling.acquire()
        sent.append(t.now)
        t.now += 0.5
    for i, start in enumerate(sent):
        inside = [s for s in sent[i:] if s - start < WINDOW_SECONDS]
        assert len(inside) <= 5


def test_one_window_per_connection_and_none_without_a_limit():
    a = ceiling_for("fhir:tenant-a", 200)
    assert ceiling_for("fhir:tenant-a", 200) is a
    assert ceiling_for("fhir:tenant-b", 200) is not a
    assert ceiling_for("fhir:tenant-c", None) is None
    changed = ceiling_for("fhir:tenant-a", 100)
    assert changed is not a and changed.per_minute == 100


def test_the_limit_must_be_positive():
    with pytest.raises(ValueError):
        RequestCeiling(0)


@pytest.mark.asyncio
async def test_installed_as_a_hook_every_request_the_client_sends_counts():
    t = FakeTime()
    ceiling = RequestCeiling(2, clock=t.clock, sleep=t.sleep)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    async with httpx.AsyncClient(
        transport=transport, event_hooks={"request": [request_hook(ceiling)]}
    ) as client:
        for _ in range(3):
            await client.get("https://ehr.example.org/fhir/Patient")
    assert len(t.slept) == 1
