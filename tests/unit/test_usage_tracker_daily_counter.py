"""The first LangChain agent run of each day is tracked, not failed.

UsageTracker.track_ai_agent_request incremented the tenant's daily counter and, when the count was 1,
called self.cache.expire(), which RedisCache doesn't have. With Redis up, every tenant's first LangChain
run of the day raised AttributeError inside the run, which reported "model cascade failed". Found
3 Dec 2026: a host test passed or failed depending on whether a stack's Redis was reachable.
"""
import pytest

from core.cache import RedisCache


class _Cache:
    """Only RedisCache's own methods, so a call to one it lacks fails as it would."""

    def __init__(self):
        self.counts = {}
        self.ttls = {}

    async def incr_with_ttl(self, key, ttl_seconds):
        self.counts[key] = self.counts.get(key, 0) + 1
        if self.counts[key] == 1:
            self.ttls[key] = ttl_seconds
        return self.counts[key]

    async def increment(self, key, delta=1):
        self.counts[key] = self.counts.get(key, 0) + delta
        return self.counts[key]

    async def get(self, key):
        return None

    async def set(self, key, value, expire=None):
        return True


def test_the_fake_cache_offers_nothing_redis_cache_lacks():
    assert all(hasattr(RedisCache, name) for name in vars(_Cache) if not name.startswith("_"))


@pytest.mark.asyncio
async def test_the_first_langchain_request_of_the_day_sets_the_counter_and_its_expiry(monkeypatch):
    import core.usage_tracker as usage_tracker

    cache = _Cache()

    async def get_cache():
        return cache

    monkeypatch.setattr(usage_tracker, "get_cache", get_cache)
    tracker = usage_tracker.UsageTracker()
    for _ in range(2):
        await tracker.track_ai_agent_request(
            tenant_id="t1", adapter_type="langchain", agent_id="a1", request_type="execute",
            duration_ms=5.0, success=True)
    (key,) = [k for k in cache.counts if k.startswith("ai_agent_daily:t1:")]
    assert cache.counts[key] == 2
    assert 0 < cache.ttls[key] <= 24 * 3600
