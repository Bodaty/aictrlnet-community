"""Unit tests never reach a live Redis, and the rate limiter starts each test from zero.

12 Dec 2026: on the host, REDIS_HOST defaults to localhost and the fq stack publishes Redis on
6379, so a host unit run counted the public Instant Check limits in the live stack's Redis.
test_public_entry then failed with a 429 whenever four runs, from any lane, shared a minute.
The unit conftests now run every test with Redis down (smoke_common/unit_redis_guard.py).
"""

import pytest

import core.cache as cache
import core.rate_limit as rate_limit


class _Recorder:
    def __init__(self):
        self.calls = []

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError("a unit test dialled Redis")


@pytest.mark.asyncio
async def test_get_cache_never_dials_redis(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(cache.aioredis, "from_url", recorder)
    monkeypatch.setattr(cache, "_cache", None)

    store = await cache.get_cache()

    assert recorder.calls == []
    assert store._redis_client is None
    assert await store.incr_with_ttl("ratelimit:probe:127.0.0.1", 60) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("run", [1, 2])
async def test_the_limiter_counts_from_zero_in_every_test(run):
    assert rate_limit._memory_windows == {}
    assert await rate_limit.count_in_window("public_feedback", "127.0.0.1", 60) == 1
    assert await rate_limit.count_in_window("public_feedback", "127.0.0.1", 60) == 2
