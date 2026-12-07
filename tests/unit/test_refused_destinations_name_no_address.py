"""A refused destination never tells the caller which address its host resolves to (Community).

History (6 Dec 2026, tranche 4a of the error-text fix): core.ssrf refused a host with "host X resolves to
blocked address 10.0.0.5", and the adapter-config and bridge endpoints answered that text to the caller.
Anyone allowed to save a setting could map which internal names exist and what they resolve to. Now the
check's message names the host only (the address goes to the log), and the endpoints answer a fixed
sentence. The repo-wide guard is test_no_handler_answers_a_refused_destination_with_its_reason in
tests/integration/regressions/test_api_errors_carry_no_exception_text.py.

Caught by our own review, no Trello card.
"""

import logging

import pytest
from fastapi import HTTPException

PRIVATE = "10.0.0.5"


@pytest.fixture
def pinned(monkeypatch):
    import core.ssrf as ssrf

    monkeypatch.delenv("OUTBOUND_PRIVATE_HOSTS_ALLOWED", raising=False)
    monkeypatch.setattr(ssrf, "_resolve", lambda host: {PRIVATE})
    return ssrf


@pytest.mark.parametrize("check", ["url", "user_url", "user_host", "settings"])
def test_the_check_names_the_host_and_logs_the_address(pinned, caplog, check):
    calls = {
        "url": lambda: pinned.validate_outbound_url("https://models.internal.test/v1"),
        "user_url": lambda: pinned.validate_user_destination("https://models.internal.test/v1"),
        "user_host": lambda: pinned.check_user_host("models.internal.test", 5432),
        "settings": lambda: pinned.check_user_destinations({"base_url": "https://models.internal.test/v1"}),
    }
    with caplog.at_level(logging.WARNING, logger="core.ssrf"):
        with pytest.raises(pinned.SSRFError) as caught:
            calls[check]()
    assert PRIVATE not in str(caught.value), str(caught.value)
    assert "models.internal.test" in str(caught.value)
    assert PRIVATE in " ".join(r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_refused_adapter_setting_answers_a_fixed_sentence(pinned, monkeypatch):
    import uuid

    from api.v1.endpoints import adapter_config
    from schemas.adapter_config import AdapterConfigUpdate

    async def owned(*args, **kwargs):
        return None

    async def update_config(self, config_id, user_id, update_data):
        pinned.check_user_destinations({"base_url": "https://models.internal.test/v1"})

    monkeypatch.setattr(adapter_config, "_own_config_for_write", owned)
    monkeypatch.setattr(adapter_config.AdapterConfigService, "update_config", update_config)
    with pytest.raises(HTTPException) as caught:
        await adapter_config.update_adapter_config(
            config_id=uuid.uuid4(), update_data=AdapterConfigUpdate(settings={}), db=None,
            current_user={"id": "u1", "tenant_id": "t1"})
    assert (caught.value.status_code, caught.value.detail) == (
        400, "a host or url in the settings is not an allowed destination")


@pytest.mark.asyncio
async def test_a_refused_bridge_url_answers_a_fixed_sentence(pinned, monkeypatch):
    from api.v1.endpoints import bridge

    async def create_connection(self, **kwargs):
        pinned.validate_outbound_url("https://models.internal.test/hook")

    monkeypatch.setattr(bridge.BridgeService, "create_connection", create_connection)
    request = bridge.BridgeConnectionRequest(name="b", source_type="webhook", target_type="webhook",
                                             config={"url": "https://models.internal.test/hook"})
    with pytest.raises(HTTPException) as caught:
        await bridge.create_bridge_connection(request=request, db=None, current_user={"id": "u1", "tenant_id": "t1"})
    assert (caught.value.status_code, caught.value.detail) == (
        400, "a url in the bridge settings is not an allowed destination")


def test_the_browser_check_names_the_host_and_logs_the_address(monkeypatch, caplog):
    from mcp_server import browser_safety

    monkeypatch.setattr(browser_safety, "_resolve_host", lambda host: {PRIVATE})
    with caplog.at_level(logging.WARNING, logger="mcp_server.browser_safety"):
        with pytest.raises(browser_safety.BrowserSafetyError) as caught:
            browser_safety.validate_url("https://intranet.internal.test/")
    assert PRIVATE not in str(caught.value) and "intranet.internal.test" in str(caught.value)
    assert PRIVATE in " ".join(r.getMessage() for r in caplog.records)
