"""A run on an external automation platform is recorded, cost included.

POST /platform-integration/execute called db.commit() and db.refresh() without await on an async
session, so the run's row was never committed and the session closed with it unsaved: no run
history, and no spend for budget alerts to measure.
"""
from datetime import datetime

import pytest

pytestmark = pytest.mark.asyncio


class _Session:
    """Keeps added rows; a commit marks them saved, a refresh fills in what the database would."""

    def __init__(self):
        self.added, self.saved = [], []

    def add(self, row):
        self.added.append(row)

    async def commit(self):
        self.saved = [(row, row.status, row.estimated_cost) for row in self.added]

    async def refresh(self, row):
        row.id = row.id or 1
        row.execution_metadata = row.execution_metadata or {}


@pytest.fixture
def platform(monkeypatch):
    from services.platform_adapters.base import ExecutionResponse, ExecutionStatus
    from services.platform_adapters import PlatformAdapterService
    from services.platform_credential_service import PlatformCredentialService

    class _Adapter:
        async def execute_workflow(self, credentials, request):
            return ExecutionResponse(execution_id="ext-9", status=ExecutionStatus.COMPLETED,
                                     output_data={"ok": True}, completed_at=datetime.utcnow(),
                                     duration_ms=1200, cost_estimate=42)

    async def credential_data(self, credential_id, user_id):
        return {"api_key": "synthetic"}

    monkeypatch.setattr(PlatformCredentialService, "get_credential_data", credential_data)
    monkeypatch.setattr(PlatformAdapterService, "get_adapter_instance", lambda self, platform: _Adapter())


async def test_a_platform_run_is_committed_with_its_cost(platform):
    from api.v1.platform_integration import execute_platform_workflow
    from schemas.platform_integration import PlatformExecutionCreate

    db = _Session()
    request = PlatformExecutionCreate(workflow_id="wf-1", node_id="n-1", platform="n8n",
                                      external_workflow_id="ext-wf", credential_id=7)
    response = await execute_platform_workflow(request, current_user={"id": "u-1"}, db=db)

    [(row, status, cost)] = db.saved
    assert (status, cost) == ("completed", 42)
    assert response.id == 1 and response.estimated_cost == 42 and response.external_execution_id == "ext-9"
