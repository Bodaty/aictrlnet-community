"""The platform-integration caches store what they're given, and a metrics miss computes them.

Three callers passed `ttl=` to RedisCache.set, whose parameter is `expire`, so each raised
TypeError and nothing was cached: the execution-result cache, and the monitoring loop's metrics
(caught, printed, retried every 10 s). The realtime metrics route imported a CacheService that
doesn't exist, so it always answered all-zero metrics without computing any.
"""
import asyncio

import pytest

pytestmark = pytest.mark.asyncio


class _Cache:
    """RedisCache's own signatures, keeping what is set."""

    def __init__(self):
        self.store = {}

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, expire=300):
        self.store[key] = (value, expire)
        return True


async def test_an_execution_result_is_cached_for_the_platforms_time(monkeypatch):
    from core import events
    from schemas.platform_integration import PlatformType
    from services.platform_execution_cache import PlatformExecutionCache

    async def publish(*args, **kwargs):
        pass

    monkeypatch.setattr(events.event_bus, "publish", publish)
    cache = _Cache()
    stored = await PlatformExecutionCache(db=None, cache=cache).store_result(
        PlatformType.N8N, "wf-1", {"a": 1}, {"ok": True}, execution_time_ms=900)
    assert stored is True
    [(value, expire)] = cache.store.values()
    assert value["output_data"] == {"ok": True} and expire == 3600


async def test_the_monitoring_loop_caches_its_metrics_for_a_minute(monkeypatch):
    from services.platform_monitoring_service import PlatformMonitoringService
    import services.platform_monitoring_service as monitoring

    cache = _Cache()
    service = PlatformMonitoringService(db=None, cache=cache)

    async def recent(user_id, minutes=5):
        return []

    async def no_anomalies(executions):
        return []

    async def metrics(executions):
        return {"executions": {"total": 0}}

    async def publish(*args, **kwargs):
        pass

    async def stop(seconds):
        raise asyncio.CancelledError

    monkeypatch.setattr(service, "_get_recent_executions", recent)
    monkeypatch.setattr(service, "_detect_anomalies", no_anomalies)
    monkeypatch.setattr(service, "_calculate_real_time_metrics", metrics)
    monkeypatch.setattr(monitoring.event_bus, "publish", publish)
    monkeypatch.setattr(monitoring.asyncio, "sleep", stop)
    await service._monitor_executions("u-1")
    assert cache.store["platform_metrics:u-1"] == ({"executions": {"total": 0}}, 60)


async def test_realtime_metrics_are_computed_when_the_cache_has_none(monkeypatch):
    from api.v1 import platform_integration
    from services.platform_monitoring_service import PlatformMonitoringService

    async def recent(self, user_id, minutes=5):
        return ["run-1", "run-2"]

    async def metrics(self, executions):
        return {"executions": {"total": len(executions)}}

    async def empty_cache():
        return _Cache()

    monkeypatch.setattr(PlatformMonitoringService, "_get_recent_executions", recent)
    monkeypatch.setattr(PlatformMonitoringService, "_calculate_real_time_metrics", metrics)
    monkeypatch.setattr(platform_integration, "get_cache", empty_cache, raising=False)
    answer = await platform_integration.get_real_time_metrics(current_user={"id": "u-1"}, db=None)
    assert answer == {"executions": {"total": 2}}
