"""An adapter's rate_limit_per_minute limits requests per rolling minute, retries included.

It was an asyncio.Semaphore(rate_limit_per_minute): a cap on concurrent requests, so an adapter set to
5 a minute made any number of calls a minute, 5 at a time. Vendors publish per-minute quotas, and
exceeding one can get a customer's credentials throttled or blocked. The base adapter now uses the
same rolling-window ceiling the EHR clients use (core.request_ceiling). Every execute() call counts,
retries and callers that skip handle_request included, and the window belongs to the adapter and its
credentials, so instances built per call share it.

A fake clock: sleeping advances it, so the test measures waits without waiting.
"""
import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterConfig, AdapterRequest, AdapterResponse
from core.request_ceiling import WINDOW_SECONDS, RequestCeiling, reset_ceilings


@pytest.fixture(autouse=True)
def _fresh_windows():
    reset_ceilings()
    yield
    reset_ceilings()


class _Clock:
    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.slept.append(round(seconds, 3))
        self.now += seconds


class _Adapter(BaseAdapter):
    def __init__(self, config, fail_first=0):
        super().__init__(config)
        self.calls = []
        self._fail_first = fail_first

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    def get_capabilities(self):
        # A read: idempotent, so it is retried (a non-idempotent capability is attempted once).
        return [AdapterCapability(name="ping", description="ping", required_parameters=[], idempotent=True)]

    async def execute(self, request):
        self.calls.append(request.id)
        if len(self.calls) <= self._fail_first:
            raise RuntimeError("upstream hiccup")
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data={}, duration_ms=1.0)


async def _ready(limit, clock, **kwargs):
    adapter = _Adapter(AdapterConfig(name="limited", category=AdapterCategory.UTILITY,
                                     rate_limit_per_minute=limit, retry_delay_seconds=0), **kwargs)
    if limit:
        adapter._rate_limiter = RequestCeiling(limit, clock=clock, sleep=clock.sleep)
    await adapter.start()
    return adapter


@pytest.mark.asyncio
async def test_the_sixth_request_in_a_minute_waits_for_the_window():
    clock = _Clock()
    adapter = await _ready(5, clock)
    try:
        for _ in range(7):
            response = await adapter.handle_request(AdapterRequest(capability="ping", parameters={}))
            assert response.status == "success"
    finally:
        await adapter.stop()
    # The first five go at once; the sixth and seventh wait for the oldest to leave the window.
    assert clock.slept == [WINDOW_SECONDS] and len(adapter.calls) == 7


@pytest.mark.asyncio
async def test_retries_count_against_the_limit():
    clock = _Clock()
    adapter = await _ready(2, clock, fail_first=2)  # two failed attempts, then success
    try:
        response = await adapter.handle_request(AdapterRequest(capability="ping", parameters={}))
    finally:
        await adapter.stop()
    assert response.status == "success" and len(adapter.calls) == 3
    assert clock.slept == [WINDOW_SECONDS]  # the third attempt waited: the vendor counted the first two


@pytest.mark.asyncio
async def test_no_limit_means_no_waiting():
    clock = _Clock()
    adapter = await _ready(None, clock)
    try:
        for _ in range(20):
            await adapter.handle_request(AdapterRequest(capability="ping", parameters={}))
    finally:
        await adapter.stop()
    assert adapter._rate_limiter is None and clock.slept == []


@pytest.mark.asyncio
async def test_a_direct_execute_call_waits_too():
    """The AI step, notifications and the event bus call execute() without handle_request."""
    clock = _Clock()
    adapter = await _ready(2, clock)
    try:
        for _ in range(3):
            await adapter.execute(AdapterRequest(capability="ping", parameters={}))
    finally:
        await adapter.stop()
    assert clock.slept == [WINDOW_SECONDS] and len(adapter.calls) == 3


class _Subclass(_Adapter):
    async def execute(self, request):
        return await super().execute(request)


@pytest.mark.asyncio
async def test_a_subclass_calling_super_counts_once():
    clock = _Clock()
    adapter = _Subclass(AdapterConfig(name="sub", category=AdapterCategory.UTILITY, rate_limit_per_minute=2))
    adapter._rate_limiter = RequestCeiling(2, clock=clock, sleep=clock.sleep)
    for _ in range(2):
        await adapter.execute(AdapterRequest(capability="ping", parameters={}))
    assert clock.slept == [] and len(adapter.calls) == 2


def _config(api_key, name="shared"):
    return AdapterConfig(name=name, category=AdapterCategory.UTILITY, rate_limit_per_minute=3, api_key=api_key)


def test_instances_on_the_same_credentials_share_one_window():
    """Callers build an adapter per call (a Gmail poll, an agent run); the vendor counts per account."""
    first, second = _Adapter(_config("key-a")), _Adapter(_config("key-a"))
    other_key, other_adapter = _Adapter(_config("key-b")), _Adapter(_config("key-a", name="other"))
    assert first._rate_limiter is second._rate_limiter
    assert other_key._rate_limiter is not first._rate_limiter
    assert other_adapter._rate_limiter is not first._rate_limiter


def test_the_window_key_holds_no_secret():
    adapter = _Adapter(_config("sk-very-secret-value"))
    assert "sk-very-secret-value" not in adapter._rate_limit_key()


def test_the_configured_limit_builds_a_rolling_window_not_a_semaphore():
    adapter = _Adapter(AdapterConfig(name="limited", category=AdapterCategory.UTILITY, rate_limit_per_minute=7))
    assert isinstance(adapter._rate_limiter, RequestCeiling) and adapter._rate_limiter.per_minute == 7
