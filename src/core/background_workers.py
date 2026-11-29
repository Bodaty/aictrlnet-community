"""The pollers a service process starts on its own.

The scheduler, sweeps, dispatchers and purges run in every edition process and
act on every tenant. On a stack running the test gate they would race the
tests for the tests' own rows, so they start only while
BACKGROUND_WORKERS_ENABLED is on (default). Event subscribers are not pollers:
they react to events a caller raised and stay on.
"""

import inspect
import logging
from typing import Awaitable, Callable, List, Union

from core.config import get_settings

logger = logging.getLogger(__name__)

_started: List[str] = []


def background_workers_enabled() -> bool:
    return get_settings().BACKGROUND_WORKERS_ENABLED


def record_started(name: str) -> None:
    if name not in _started:
        _started.append(name)


def started_workers() -> List[str]:
    """The pollers this process has started (what the gate's guard checks)."""
    return list(_started)


async def start_worker(name: str, start: Callable[[], Union[None, Awaitable[None]]]) -> bool:
    """Start a poller unless background workers are off; True when started."""
    if not background_workers_enabled():
        logger.info("%s not started (BACKGROUND_WORKERS_ENABLED=false)", name)
        return False
    result = start()
    if inspect.isawaitable(result):
        await result
    record_started(name)
    return True


class Backoff:
    """How long a poller sleeps before its next tick, backing off while the database is down.

    A poller calls ``succeeded()`` after a good tick and ``failed(exc)`` after a bad one. When the
    error means no database connection could be had (``core.db_capacity.is_db_unavailable``: a full
    pool, too many connections, a refused or timed-out connect), ``failed`` logs one warning line
    and returns True, and ``delay()`` doubles from the tick interval up to ``cap_seconds``; the
    poller should not log a traceback for it. Any other error returns False and leaves the delay
    alone, so the caller logs it as before.
    """

    def __init__(self, name: str, tick_seconds: float, cap_seconds: float = 300.0):
        self.name = name
        self.tick_seconds = tick_seconds
        self.cap_seconds = max(cap_seconds, tick_seconds)
        self.failures = 0

    def succeeded(self) -> None:
        if self.failures:
            logger.info("%s: database reachable again after %d failed tick(s)", self.name, self.failures)
        self.failures = 0

    def failed(self, exc: BaseException) -> bool:
        from core.db_capacity import is_db_unavailable

        if not is_db_unavailable(exc):
            return False
        self.failures += 1
        logger.warning("%s: database unavailable (%s: %s); next tick in %.0fs", self.name,
                       type(exc).__name__, exc, self.delay())
        return True

    def delay(self) -> float:
        if not self.failures:
            return self.tick_seconds
        return min(self.cap_seconds, self.tick_seconds * (2 ** self.failures))
