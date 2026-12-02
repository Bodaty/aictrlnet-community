"""A per-connection ceiling on outbound requests, for any adapter.

Some vendors cap the calls an integration may make: eClinicalWorks allows 250 a
minute per practice, counting its token endpoint, and refuses everything for
the rest of the minute once that is exceeded. Backing off after a 429 is too
late there, so the adapter waits before it sends instead.

A ceiling is a rolling 60-second window keyed by connection: the request that
would be the (N+1)th inside the window sleeps until the oldest one leaves it.
Install it on an httpx client as a request event hook (``request_hook``), so
every request that client sends counts, retries and token refreshes included.

In-process only. That suffices where one worker owns a connection's traffic at
a time, as the EHR sync does (one run per practice); it does not coordinate
separate processes.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Awaitable, Callable, Deque, Dict, Optional

WINDOW_SECONDS = 60.0


class RequestCeiling:
    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if per_minute < 1:
            raise ValueError("per_minute must be at least 1")
        self.per_minute = per_minute
        self._clock = clock
        self._sleep = sleep
        self._sent: Deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Return once one more request fits in the window, and count it."""
        async with self._lock:
            while True:
                now = self._clock()
                while self._sent and now - self._sent[0] >= WINDOW_SECONDS:
                    self._sent.popleft()
                if len(self._sent) < self.per_minute:
                    self._sent.append(now)
                    return
                await self._sleep(WINDOW_SECONDS - (now - self._sent[0]))


_CEILINGS: Dict[str, RequestCeiling] = {}


def ceiling_for(key: str, per_minute: Optional[int]) -> Optional[RequestCeiling]:
    """The shared ceiling for one connection, or None when it has no limit.

    One instance per key, so every client a connection opens draws on the same
    window. A changed limit replaces the window.
    """
    if not per_minute:
        _CEILINGS.pop(key, None)
        return None
    current = _CEILINGS.get(key)
    if current is None or current.per_minute != per_minute:
        current = RequestCeiling(per_minute)
        _CEILINGS[key] = current
    return current


def request_hook(ceiling: RequestCeiling):
    """An httpx ``event_hooks["request"]`` entry that waits on ``ceiling``."""

    async def wait_for_room(_request) -> None:
        await ceiling.acquire()

    return wait_for_room


def reset_ceilings() -> None:
    """Tests only: forget every window."""
    _CEILINGS.clear()


__all__ = [
    "RequestCeiling",
    "WINDOW_SECONDS",
    "ceiling_for",
    "request_hook",
    "reset_ceilings",
]
