"""The four platform-execution MCP tools load the caller's stored credential and reach the adapter.

``_execute_platform`` built ``CredentialService(db)``, whose constructor takes a config dict, so
every call failed with "Unknown credential backend: <coroutine object AsyncSession.get ...>";
past that, it built the adapter with ``credentials=`` and called ``execute(id, data)``, neither of
which the platform adapters have (found by the tier-A MCP sweep's class dump, 3 Dec 2026).
"""
import sys as _sys
import pathlib as _pathlib

import pytest
import pytest_asyncio
from sqlalchemy import text

for _root in _pathlib.Path(__file__).resolve().parents:  # tests/smoke_common, wherever it is mounted
    if (_root / "tests" / "smoke_common" / "sweep_residue.py").is_file():
        _sys.path.append(str(_root / "tests"))
        break
else:
    _sys.path.append("/workspace/tests")

from smoke_common.db_session_defaults import as_tenant  # noqa: E402
from smoke_common.sweep_residue import create_sweep_owner, delete_owned_rows  # noqa: E402

from core.services.credential_service import CredentialService  # noqa: E402
from mcp_server import tool_executor  # noqa: E402
from mcp_server.tool_executor import ToolExecutionError  # noqa: E402
from schemas.platform_integration import PlatformCredentialCreate  # noqa: E402
from services.platform_adapters import ExecutionResponse, ExecutionStatus  # noqa: E402
from services.platform_adapters.make_adapter import MakeAdapter  # noqa: E402
from services.platform_adapters.n8n_adapter import N8nAdapter  # noqa: E402
from services.platform_adapters.power_automate_adapter import PowerAutomateAdapter  # noqa: E402
from services.platform_adapters.zapier_adapter import ZapierAdapter  # noqa: E402
from services.platform_credential_service import PlatformCredentialService  # noqa: E402

TOOLS = [
    # tool, platform, adapter, the tool's id argument
    ("execute_n8n_workflow", "n8n", N8nAdapter, "workflow_id"),
    ("execute_zapier_zap", "zapier", ZapierAdapter, "zap_id"),
    ("execute_make_scenario", "make", MakeAdapter, "scenario_id"),
    ("execute_power_automate_flow", "power_automate", PowerAutomateAdapter, "flow_id"),
]
SECRET = {"api_key": "k-123", "base_url": "https://automation.invalid"}


@pytest_asyncio.fixture
async def owner(db):
    owner = await create_sweep_owner(db)
    as_tenant(db, owner.tenant_id)  # bound to the caller's tenant for every transaction, as a request is
    await db.rollback()
    try:
        yield owner
    finally:
        await delete_owned_rows(db, owner.tenant_id, owner.user_id)


async def _store(db, owner, platform: str) -> int:
    created = await PlatformCredentialService(db).create_credential(
        owner.user_id,
        PlatformCredentialCreate(name=f"{platform} test", platform=platform, auth_method="api_key",
                                 credentials=SECRET),
        tenant_id=owner.tenant_id,
    )
    return created.id


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,platform,adapter,id_arg", TOOLS, ids=[t[0] for t in TOOLS])
async def test_the_tool_reaches_its_adapter_with_the_stored_credential(
        db, owner, monkeypatch, tool, platform, adapter, id_arg):
    credential_id = await _store(db, owner, platform)
    calls = []

    async def _execute_workflow(self, credentials, request):
        calls.append((credentials, request))
        return ExecutionResponse(execution_id="ext-1", status=ExecutionStatus.COMPLETED,
                                 output_data={"ok": True})

    monkeypatch.setattr(adapter, "execute_workflow", _execute_workflow)
    result = await tool_executor.TOOL_HANDLERS[tool](
        {"credential_id": str(credential_id), id_arg: "target-7", "input_data": {"a": 1}},
        db, owner.user_id)

    assert len(calls) == 1
    credentials, request = calls[0]
    assert credentials == SECRET
    assert (request.workflow_id, request.input_data) == ("target-7", {"a": 1})
    assert result[id_arg] == "target-7"
    assert result["execution_id"] == "ext-1" and result["status"] == "completed"
    assert result["output_data"] == {"ok": True}
    recorded = (await db.execute(text(
        "SELECT platform, external_workflow_id, credential_id, status FROM platform_executions "
        "WHERE credential_id = :c"), {"c": credential_id})).all()
    assert [tuple(r) for r in recorded] == [(platform, "target-7", credential_id, "completed")]


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_id", ["999999999", "smoke"])
async def test_a_missing_credential_is_refused_by_name(db, owner, credential_id):
    with pytest.raises(ToolExecutionError, match=f"Credential {credential_id} not found"):
        await tool_executor.TOOL_HANDLERS["execute_n8n_workflow"](
            {"credential_id": credential_id, "workflow_id": "w"}, db, owner.user_id)


@pytest.mark.asyncio
async def test_another_platforms_credential_is_refused(db, owner, monkeypatch):
    credential_id = await _store(db, owner, "zapier")

    async def _never(self, credentials, request):
        raise AssertionError("the adapter must not be called")

    monkeypatch.setattr(N8nAdapter, "execute_workflow", _never)
    with pytest.raises(ToolExecutionError, match="is a zapier credential, not n8n"):
        await tool_executor.TOOL_HANDLERS["execute_n8n_workflow"](
            {"credential_id": str(credential_id), "workflow_id": "w"}, db, owner.user_id)


@pytest.mark.parametrize("config", [object(), None, "database", ["environment"]])
def test_the_credential_service_refuses_a_config_that_is_not_a_dict(config):
    with pytest.raises(TypeError, match="config dict"):
        CredentialService(config)


def test_the_credential_service_takes_a_config_dict():
    assert CredentialService({"credential_backend": "environment"}).get_backend_type() == "environment"



CREDENTIAL_TOOLS = ["create_credential", "list_credentials", "get_credential", "delete_credential",
                    "rotate_credential", "validate_credential"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", CREDENTIAL_TOOLS)
async def test_the_credential_tools_are_declared_not_offered_and_reach_no_store(tool, monkeypatch):
    from core.services import credential_service
    from mcp_server.tools import BUSINESS_TOOLS

    def _never(*a, **k):
        raise AssertionError("a tenant-callable tool reached the deployment-wide credential store")

    monkeypatch.setattr(credential_service, "get_credential_service", _never)
    monkeypatch.setattr(credential_service.CredentialService, "__init__", _never)
    result = await tool_executor.TOOL_HANDLERS[tool](
        {"platform": "slack", "credential_id": "c", "credentials": {"k": "v"}, "new_credentials": {"k": "w"}},
        None, "user-1")
    assert result == {"status": "feature_pending", "available": False,
                      "reason": tool_executor.CREDENTIAL_TOOLS_NOT_OFFERED}
    description = {t["name"]: t for t in BUSINESS_TOOLS}[tool]["description"]
    assert "feature_pending" in description and "never exposed to tenants" in description
