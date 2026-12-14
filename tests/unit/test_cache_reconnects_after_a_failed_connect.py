"""One failed Redis connect must not leave a worker without a cache for good.

11 Dec 2026, the Instant Check re-gate on fq: `test_edition_cache_stats_override_intact[enterprise]`
got 503 "Redis not connected". `get_cache` built and connected a RedisCache once per event loop,
and in production there is one loop, so a worker whose one connect failed kept the dead instance:
no cache, no Redis counters, 503 on cache-stats, until it restarted. It now dials again on a later
call, with a backoff that doubles up to a cap, so a down Redis isn't dialled on every request.
"""

import pytest

import core.cache as cache

pytestmark = pytest.mark.real_redis_connect


class _Client:
    def __init__(self, up: bool):
        self.up = up
        self.closed = False

    async def ping(self):
        if not self.up:
            raise ConnectionError("Error 111 connecting to localhost:6379. Connection refused.")
        return True

    async def aclose(self):
        self.closed = True


class _Redis:
    """``aioredis.from_url`` whose server is down until ``up`` is set."""

    def __init__(self):
        self.up = False
        self.clients = []

    async def from_url(self, *args, **kwargs):
        client = _Client(self.up)
        self.clients.append(client)
        return client


class _AioCache:
    REDIS = "redis"

    def __init__(self, *args, **kwargs):
        pass


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def redis_down(monkeypatch):
    redis, clock = _Redis(), _Clock()
    monkeypatch.setattr(cache.aioredis, "from_url", redis.from_url)
    monkeypatch.setattr(cache, "Cache", _AioCache)
    monkeypatch.setattr(cache, "_clock", clock)
    monkeypatch.setattr(cache, "_cache", None)
    monkeypatch.setattr(cache, "_cache_loop", None)
    return redis, clock


@pytest.mark.asyncio
async def test_a_failed_connect_is_retried_after_the_backoff(redis_down):
    redis, clock = redis_down

    first = await cache.get_cache()
    assert first._redis_client is None
    assert len(redis.clients) == 1
    assert redis.clients[0].closed, "the refused client's pool is closed, not leaked"

    again = await cache.get_cache()
    assert again._redis_client is None
    assert len(redis.clients) == 1, "dialled again before the backoff"

    redis.up = True
    clock.now += cache.RECONNECT_BACKOFF_INITIAL_SECONDS
    recovered = await cache.get_cache()
    assert len(redis.clients) == 2
    assert recovered._redis_client is redis.clients[1]
    assert await cache.get_cache() is recovered
    assert len(redis.clients) == 2, "a connected cache dials no more"


@pytest.mark.asyncio
async def test_the_backoff_doubles_up_to_its_cap(redis_down):
    redis, clock = redis_down
    await cache.get_cache()

    waits = []
    wait = cache.RECONNECT_BACKOFF_INITIAL_SECONDS
    for _ in range(12):
        dials = len(redis.clients)
        clock.now += wait - 0.01
        await cache.get_cache()
        assert len(redis.clients) == dials, f"dialled {wait - 0.01:.2f}s into a {wait}s backoff"
        clock.now += 0.01
        await cache.get_cache()
        assert len(redis.clients) == dials + 1
        waits.append(wait)
        wait = min(wait * 2, cache.RECONNECT_BACKOFF_MAX_SECONDS)

    assert waits[1] == 2 * waits[0]
    assert waits[-1] == cache.RECONNECT_BACKOFF_MAX_SECONDS
