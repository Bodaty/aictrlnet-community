"""BaseAdapter retries only an idempotent capability.

_execute_with_retry retried any failure up to config.max_retries, timeouts included, so a send that
timed out after the vendor accepted it went out again. A capability is now attempted once unless it is
marked idempotent, and a caller's AdapterRequest.max_attempts can lower that, never raise it.
"""
import asyncio

import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterConfig, AdapterRequest, AdapterResponse


class _Flaky(BaseAdapter):
    def __init__(self, config, behaviour):
        super().__init__(config)
        self.calls = []
        self._behaviour = behaviour

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    def get_capabilities(self):
        return [AdapterCapability(name="send_message", description="send", required_parameters=[]),
                AdapterCapability(name="get_message", description="read", required_parameters=[],
                                  idempotent=True)]

    async def execute(self, request):
        self.calls.append(request.capability)
        if self._behaviour == "hang":
            await asyncio.sleep(10)
        raise ConnectionError("upstream reset")


async def _run(behaviour, capability, **request_kwargs):
    adapter = _Flaky(AdapterConfig(name="flaky", category=AdapterCategory.UTILITY, max_retries=3,
                                   retry_delay_seconds=0, timeout_seconds=1), behaviour)
    await adapter.start()
    try:
        response = await adapter.handle_request(
            AdapterRequest(capability=capability, parameters={}, timeout_override=1, **request_kwargs))
    finally:
        await adapter.stop()
    return adapter, response


@pytest.mark.asyncio
async def test_a_send_that_times_out_is_attempted_once():
    adapter, response = await _run("hang", "send_message")
    assert response.status == "error" and adapter.calls == ["send_message"]


@pytest.mark.asyncio
async def test_a_failed_send_is_attempted_once():
    adapter, response = await _run("fail", "send_message")
    assert response.status == "error" and adapter.calls == ["send_message"]


@pytest.mark.asyncio
async def test_a_read_retries():
    adapter, response = await _run("fail", "get_message")
    assert response.status == "error" and adapter.calls == ["get_message"] * 3


@pytest.mark.asyncio
async def test_a_caller_can_lower_attempts_but_not_raise_them():
    adapter, _ = await _run("fail", "get_message", max_attempts=1)
    assert adapter.calls == ["get_message"]
    adapter, _ = await _run("fail", "send_message", max_attempts=5)
    assert adapter.calls == ["send_message"]


@pytest.mark.asyncio
async def test_an_unknown_capability_is_attempted_once():
    adapter, _ = await _run("fail", "not_declared")
    assert adapter.calls == ["not_declared"]


class _Raising(_Flaky):
    def __init__(self, config, error):
        super().__init__(config, "fail")
        self._error = error

    async def execute(self, request):
        self.calls.append(request.capability)
        raise self._error


@pytest.mark.asyncio
async def test_a_phi_refusal_reaches_the_caller_as_itself_and_is_not_retried():
    """A refusal is an answer, not an outage: an error response would send a fallback to the next
    provider (R-04)."""
    from core.phi_egress import PHIEgressRefused

    calls = []

    class _Refusing(_Raising):
        async def execute(self, request):
            calls.append(request.capability)
            raise PHIEgressRefused("refused")

    adapter = _Refusing(AdapterConfig(name="phi", category=AdapterCategory.UTILITY, max_retries=3,
                                      retry_delay_seconds=0), None)
    await adapter.start()
    try:
        with pytest.raises(PHIEgressRefused):
            await adapter.handle_request(AdapterRequest(capability="get_message", parameters={}))
    finally:
        await adapter.stop()
    assert calls == ["get_message"]


@pytest.mark.asyncio
async def test_an_org_key_failure_reaches_the_caller_as_itself_and_is_not_retried():
    from llm.org_keys import OrgKeyCallFailed

    calls = []

    class _Once(_Raising):
        async def execute(self, request):
            calls.append(request.capability)
            raise OrgKeyCallFailed("openai")

    adapter = _Once(AdapterConfig(name="org", category=AdapterCategory.UTILITY, max_retries=3,
                                  retry_delay_seconds=0), None)
    await adapter.start()
    try:
        with pytest.raises(OrgKeyCallFailed):
            await adapter.handle_request(AdapterRequest(capability="get_message", parameters={}))
    finally:
        await adapter.stop()
    assert calls == ["get_message"]


@pytest.mark.asyncio
async def test_a_failure_s_text_is_returned_to_the_caller_but_never_logged_or_recorded(caplog):
    """An adapter's error text may echo the request (a prompt, a document, a key)."""
    secret = "patient Jane Roe, DOB 1970-01-01"
    adapter = _Raising(AdapterConfig(name="echo", category=AdapterCategory.UTILITY, max_retries=2,
                                     retry_delay_seconds=0), ValueError(f"bad input: {secret}"))
    await adapter.start()
    try:
        with caplog.at_level("DEBUG"):
            response = await adapter.handle_request(AdapterRequest(capability="get_message", parameters={}))
    finally:
        await adapter.stop()
    assert response.status == "error" and secret in response.error
    assert secret not in caplog.text
    assert secret not in (adapter.metrics.last_error or "")
    assert adapter.metrics.last_error == "ValueError"


@pytest.mark.asyncio
async def test_a_caller_that_handles_errors_gets_the_adapter_s_own_exception():
    """The AI step reads the exception's type for its fallback and its on_error output."""
    adapter = _Raising(AdapterConfig(name="own", category=AdapterCategory.UTILITY, max_retries=3,
                                     retry_delay_seconds=0), TimeoutError("slow"))
    await adapter.start()
    try:
        with pytest.raises(TimeoutError):
            await adapter.handle_request(AdapterRequest(capability="get_message", parameters={},
                                                        raise_errors=True, max_attempts=1))
    finally:
        await adapter.stop()
    assert adapter.calls == ["get_message"] and adapter.metrics.failed_requests == 1
