"""A tool that fails after it may have written is reported as that, never run again or called queued.

Rulings 3 and 4 on the commit-then-fail sweep (coordinator2, 3 Dec 2026; fix-queue "Tools that
report failure after their side effect committed"):
- ``ToolDispatcher._dynamic_route`` caught ``TypeError`` around the service call and fell back to
  the legacy route. A TypeError raised inside the service, after it wrote, then ran the tool a
  second time. A signature mismatch is now decided by binding the arguments before the call.
- ``AdapterService.execute_action`` swallowed any exception from the adapter call, including one
  after the request reached the external system, and answered "queued" with success. Nothing
  queues the action, so the answer was false. It now reports what happened: done, failed (and
  that the call may have reached the system), or not sent.
"""

import asyncio
from types import SimpleNamespace

import pytest

from services.adapter import AdapterService
from services.tool_dispatcher import ToolDispatcher


class _Writer:
    def __init__(self):
        self.calls = 0

    async def write(self, name: str, user_id: str):
        self.calls += 1
        raise TypeError("'NoneType' object is not subscriptable")  # after the write, inside the service

    async def needs_more(self, name: str, required_flag: bool, user_id: str):
        self.calls += 1


def _dispatcher(service):
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._services = {"writer": service}
    return dispatcher


@pytest.mark.asyncio
async def test_a_type_error_inside_the_service_is_a_failure_not_a_second_route():
    service = _Writer()
    tool = SimpleNamespace(name="write_it", handler="writer.write")
    result = await _dispatcher(service)._dynamic_route(tool, {"name": "x"}, "user-1", None)
    assert result is not None, "fell back to the legacy route, which would run the write again"
    assert result.success is False
    assert service.calls == 1


@pytest.mark.asyncio
async def test_a_signature_mismatch_falls_back_without_calling_the_service():
    service = _Writer()
    tool = SimpleNamespace(name="write_it", handler="writer.needs_more")
    assert await _dispatcher(service)._dynamic_route(tool, {"name": "x"}, "user-1", None) is None
    assert service.calls == 0


class _Result:
    def __init__(self, row):
        self.row = row

    def scalar_one_or_none(self):
        return self.row

    def scalar_one(self):
        return self.row


class _Db:
    async def execute(self, _query):
        return _Result(SimpleNamespace(id="adapter-1"))


def _registry(monkeypatch, instance):
    import adapters.registry as registry

    async def get_adapter(_name):
        return instance

    monkeypatch.setattr(registry.adapter_registry, "get_adapter", get_adapter)


@pytest.mark.asyncio
async def test_an_adapter_call_that_raises_is_reported_failed_never_queued(monkeypatch):
    class Failing:
        async def handle_request(self, _request):
            raise ConnectionResetError("reset after the request was sent")

    _registry(monkeypatch, Failing())
    result = await AdapterService(_Db()).execute_action("slack", "send_message", {"text": "hi"}, "user-1")
    assert result["success"] is False and result["status"] == "failed"
    assert "may have reached" in result["error"]
    assert "reset after the request" not in result["error"], "the adapter's own error text reached the caller"


@pytest.mark.asyncio
async def test_no_running_adapter_is_reported_not_sent(monkeypatch):
    _registry(monkeypatch, None)
    result = await AdapterService(_Db()).execute_action("slack", "send_message", {"text": "hi"}, "user-1")
    assert result["success"] is False and result["status"] == "not_sent"
    assert "queued" not in str(result)


@pytest.mark.asyncio
async def test_a_request_that_fails_after_saving_its_workflow_answers_with_it_not_a_second_one():
    """nl_to_workflow: a failure after the workflow was committed saved a fallback workflow too."""
    from services.nlp import NLPService

    saved = SimpleNamespace(id="wf-saved", name="Saved workflow")
    service = NLPService.__new__(NLPService)
    service.db = None
    service.security_service = SimpleNamespace(validate_prompt=lambda _p, _u: SimpleNamespace(
        allowed=True, level="low", issues=[], sanitized_prompt=None, warnings=[], reason=None))
    fallbacks = []

    async def analyze_then_fail_after_save(_prompt):
        service._saved_workflow = saved  # what _create_workflow_from_nlp records right after its commit
        raise RuntimeError("response model rejected the saved row")

    async def fallback(*_args, **_kwargs):
        fallbacks.append(1)
        return SimpleNamespace(id="wf-second", name="second")

    async def transparency(*_args, **_kwargs):
        raise ValueError("cannot describe it")

    service._analyze_intent = analyze_then_fail_after_save
    service._create_fallback_workflow = fallback
    service._build_transparency_response = transparency

    result = await service.process_natural_language("send a weekly report", context=None, user_id="user-1")
    assert fallbacks == [], "a second workflow was saved for one request"
    assert result["workflow"]["id"] == "wf-saved"
    assert any("was saved" in w for w in result["warnings"])


class _RunDb:
    """Holds one pending run; counts commits and added rows."""

    def __init__(self, execution):
        self.execution, self.commits, self.added = execution, 0, []

    async def execute(self, _query):
        return _Result(self.execution)

    def add(self, row):
        self.added.append(row)

    async def commit(self):
        self.commits += 1

    async def refresh(self, _row):
        raise RuntimeError("connection dropped after the run started")


def _pending_run():
    import uuid as _uuid

    from models.workflow_execution import WorkflowExecutionStatus

    return SimpleNamespace(id=_uuid.uuid4(), workflow_id=_uuid.uuid4(), status=WorkflowExecutionStatus.PENDING,
                           context={}, tenant_id="t1", started_at=None, completed_at=None, error_details=None)


@pytest.mark.asyncio
async def test_a_run_with_a_malformed_step_fails_before_it_is_marked_running(monkeypatch):
    """execute_workflow: the run was committed RUNNING, then node["id"] raised, leaving it RUNNING."""
    import services.workflow_execution as module
    from models.workflow_execution import WorkflowExecutionStatus

    run = _pending_run()
    db = _RunDb(run)

    async def definition(_db, _execution):
        return {"nodes": [{"id": "start", "type": "start"}, {"type": "aiProcess"}]}

    monkeypatch.setattr(module, "definition_for", definition)
    service = module.WorkflowExecutionService.__new__(module.WorkflowExecutionService)
    service.db = db
    with pytest.raises(ValueError, match="no id or type"):
        await service.start_execution(run.id)
    assert run.status == WorkflowExecutionStatus.FAILED
    assert db.added == [] and db.commits == 1


@pytest.mark.asyncio
async def test_a_started_run_is_reported_started_even_if_it_cannot_be_described(monkeypatch):
    import services.workflow_execution as module
    from models.workflow_execution import WorkflowExecutionStatus

    run = _pending_run()
    db = _RunDb(run)

    async def definition(_db, _execution):
        return {"nodes": [{"id": "start", "type": "start"}]}

    async def run_locally(*_args, **_kwargs):
        return None

    async def publish(*_args, **_kwargs):
        return None

    monkeypatch.setattr(module, "definition_for", definition)
    monkeypatch.setattr(module.event_bus, "publish", publish)
    # The run's background task goes in a registry of this test's own, and is awaited here: left
    # in the app's registry, it belongs to this test's event loop and breaks any later test that
    # gathers it (test_cancel_execution_stops_run).
    from core import background_tasks
    monkeypatch.setattr(background_tasks, "TASKS", set())
    service = module.WorkflowExecutionService.__new__(module.WorkflowExecutionService)
    service.db = db
    service._execute_workflow_locally = run_locally
    response = await service.start_execution(run.id)
    await asyncio.gather(*background_tasks.TASKS)
    assert response.status == WorkflowExecutionStatus.RUNNING and response.id == run.id
    assert len(db.added) == 1 and db.commits == 1


@pytest.mark.asyncio
async def test_a_platform_run_that_happened_is_never_reported_failed(monkeypatch):
    """MCP execute_n8n_workflow and friends: the run happened on the platform, then recording it
    raised, so the tool failed and a retry ran it on the platform again."""
    import services.platform_adapters as platform_adapters
    import services.platform_credential_service as credential_module
    from mcp_server import tool_executor
    from services.platform_adapters.base import ExecutionResponse, ExecutionStatus

    runs = []

    class Credentials:
        def __init__(self, _db):
            pass

        async def get_credential(self, _id, _user):
            return SimpleNamespace(platform="n8n")

        async def get_credential_data(self, _id, _user):
            return {"api_key": "k"}

    class Adapter:
        async def execute_workflow(self, _credentials, request):
            runs.append(request.workflow_id)
            return ExecutionResponse(execution_id="ext-1", status=ExecutionStatus.COMPLETED, output_data={"ok": 1})

    class Adapters:
        def __init__(self, _db):
            pass

        def get_adapter_instance(self, _platform):
            return Adapter()

    class Db:
        commits = 0

        def add(self, _row):
            pass

        async def commit(self):
            Db.commits += 1
            if Db.commits == 2:
                raise RuntimeError("connection dropped while recording the run")

        async def rollback(self):
            pass

    monkeypatch.setattr(credential_module, "PlatformCredentialService", Credentials)
    monkeypatch.setattr(platform_adapters, "PlatformAdapterService", Adapters)
    result = await tool_executor._handle_execute_n8n_workflow(
        {"credential_id": "7", "workflow_id": "wf-9"}, Db(), "user-1")
    assert runs == ["wf-9"]
    assert result["execution_id"] == "ext-1" and "recording it here failed" in result["warning"]


@pytest.mark.asyncio
async def test_the_conversation_template_tool_calls_the_service_with_its_request():
    """instantiate_template (conversation): passed workflow_name=/customizations= to a service that
    takes a request, so every call failed with a TypeError."""
    from schemas.workflow_templates import InstantiateTemplateRequest

    calls = []

    class Templates:
        async def instantiate_template(self, db, template_id, user_id, request):
            calls.append(request)
            return {"workflow_id": "wf-1", "workflow_name": request.name, "template_id": template_id}

    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._services = {"template_service": Templates()}
    dispatcher.db = None
    result = await dispatcher._instantiate_template(
        {"template_id": "tpl-1", "workflow_name": "Intake", "customizations": {"x": 1}}, "user-1")
    assert result.success is True, result.error
    assert isinstance(calls[0], InstantiateTemplateRequest)
    assert (calls[0].name, calls[0].parameters) == ("Intake", {"x": 1})
    assert result.data["workflow_id"] == "wf-1"


class _TemplateDb:
    """Saves what it is given; reading back after the commit fails."""

    def __init__(self):
        import uuid as _uuid

        self.info, self.commits, self.added, self._uuid = {"tenant_id": "t1"}, 0, [], _uuid

    def add(self, row):
        self.added.append(row)

    async def flush(self):
        for row in self.added:
            if getattr(row, "id", None) is None:
                row.id = self._uuid.uuid4()

    async def execute(self, _query):
        return _Result(SimpleNamespace(usage_count=0))

    async def commit(self):
        self.commits += 1

    async def refresh(self, _row):
        raise RuntimeError("connection dropped after the commit")


@pytest.mark.asyncio
async def test_a_workflow_made_from_a_template_is_answered_even_if_reading_it_back_fails(monkeypatch):
    """instantiate_template: the workflow was committed, then refresh raised, so the tool failed and a
    retry made a second workflow."""
    import services.workflow_identity as identity
    import services.workflow_template_service as module
    from schemas.workflow_templates import InstantiateTemplateRequest

    template = SimpleNamespace(name="Intake template", description="d", tags=[], category="ops",
                               workflow_definition={"nodes": [{"id": "start", "type": "start"}]})

    async def get_template(*_args, **_kwargs):
        return template

    async def not_admin(*_args):
        return False

    monkeypatch.setattr(identity, "actor_is_admin", not_admin)
    monkeypatch.setattr(module, "owner_for", lambda user_id: user_id)
    service = module.WorkflowTemplateService.__new__(module.WorkflowTemplateService)
    service.get_template = get_template
    service._apply_parameters = lambda definition, _params: definition
    db = _TemplateDb()

    result = await service.instantiate_template(
        db, "11111111-1111-1111-1111-111111111111", "user-1", InstantiateTemplateRequest(name="Intake"))
    assert db.commits == 1
    assert result["workflow_id"] is not None and result["workflow_name"] == "Intake"
    assert "reading it back failed" in result["warning"]


class _McpDb:
    def __init__(self, servers):
        self.servers, self.queries = servers, []

    async def get(self, _model, user_id):
        return SimpleNamespace(id=user_id, tenant_id="t1", is_superuser=False)

    async def scalar(self, _query):
        return False  # not a superuser

    async def execute(self, query):
        self.queries.append(query)
        servers = self.servers
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: servers))


def _mcp_client(monkeypatch, server_id):
    import nodes.implementations.mcp_node as mcp_node

    calls = []

    class Client:
        connections = {server_id: SimpleNamespace(tools=[SimpleNamespace(name="lookup")])}

        async def call_tool(self, sid, tool, arguments):
            calls.append((sid, tool, arguments))
            return {"content": [{"type": "text", "text": "found"}]}

    async def client():
        calls.append("client")
        return Client()

    monkeypatch.setattr(mcp_node, "_mcp_client", client, raising=False)  # absent on main
    return calls


@pytest.mark.asyncio
async def test_the_conversation_runs_a_tool_on_the_users_own_mcp_server(monkeypatch):
    """execute_mcp_tool: passed server=/tool= to a method taking an in-memory connection id that no
    caller could hold, so it never ran on any route."""
    calls = _mcp_client(monkeypatch, "srv-1")
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._services = {}
    dispatcher.db = _McpDb([SimpleNamespace(id="srv-1", name="crm", owner_user_id="user-1")])
    result = await dispatcher._execute_mcp_tool(
        {"server": "crm", "tool": "lookup", "arguments": {"q": "x"}}, "user-1")
    assert result.success is True, result.error
    assert [c for c in calls if c != "client"] == [("srv-1", "lookup", {"q": "x"})]
    assert result.data["server_name"] == "crm"


@pytest.mark.asyncio
async def test_the_conversation_never_runs_a_tool_on_someone_elses_mcp_server(monkeypatch):
    calls = _mcp_client(monkeypatch, "srv-2")
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._services = {}
    dispatcher.db = _McpDb([SimpleNamespace(id="srv-2", name="crm", owner_user_id="someone-else")])
    result = await dispatcher._execute_mcp_tool(
        {"server": "crm", "tool": "lookup", "arguments": {}}, "user-1")
    assert result.success is False and "not found" in result.error
    assert calls == []


def _mcp_dispatcher(servers):
    dispatcher = ToolDispatcher.__new__(ToolDispatcher)
    dispatcher._services = {}
    dispatcher.db = _McpDb(servers)
    return dispatcher


@pytest.mark.asyncio
async def test_the_conversation_lists_only_shared_and_own_mcp_servers():
    """list_mcp_servers called a method UnifiedMCPService doesn't have, so it always failed."""
    from sqlalchemy.dialects import postgresql

    dispatcher = _mcp_dispatcher([SimpleNamespace(id="srv-1", name="crm", status="connected")])
    result = await dispatcher._list_mcp_servers({}, "user-1")
    assert result.success is True, result.error
    assert result.data["servers"] == [{"id": "srv-1", "name": "crm", "status": "connected"}]
    compiled = dispatcher.db.queries[0].compile(dialect=postgresql.dialect())
    assert "owner_user_id IS NULL OR" in str(compiled) and "user-1" in compiled.params.values()


@pytest.mark.asyncio
async def test_the_conversation_discovers_tools_on_its_own_server_only(monkeypatch):
    calls = _mcp_client(monkeypatch, "srv-1")
    own = _mcp_dispatcher([SimpleNamespace(id="srv-1", name="crm", owner_user_id="user-1")])
    result = await own._discover_mcp_tools({"server": "crm", "query": "look"}, "user-1")
    assert result.success is True, result.error
    assert [t["name"] for t in result.data["tools"]] == ["lookup"]

    calls.clear()
    other = _mcp_dispatcher([SimpleNamespace(id="srv-1", name="crm", owner_user_id="someone-else")])
    refused = await other._discover_mcp_tools({"server": "crm"}, "user-1")
    assert refused.success is False and "not found" in refused.error
    assert calls == [], "someone else's server was reached"


def _mcp_endpoints(monkeypatch):
    from api.v1.endpoints import mcp as mcp_api

    calls = []

    async def register(request, db, current_user):
        calls.append(("register", request.name, request.url, current_user.id))
        return SimpleNamespace(id="srv-new", name=request.name)

    async def update(server_id, update_data, db, current_user):
        calls.append(("update", server_id, current_user.id))
        return SimpleNamespace(id=server_id, name="crm")

    async def delete(server_id, db, current_user):
        calls.append(("delete", server_id, current_user.id))
        return {"message": "MCP server deleted successfully"}

    monkeypatch.setattr(mcp_api, "register_mcp_server", register)
    monkeypatch.setattr(mcp_api, "update_mcp_server", update)
    monkeypatch.setattr(mcp_api, "delete_mcp_server", delete)
    return calls


@pytest.mark.asyncio
async def test_the_conversation_configures_its_own_mcp_server_through_the_endpoints(monkeypatch):
    calls = _mcp_endpoints(monkeypatch)
    dispatcher = _mcp_dispatcher([SimpleNamespace(id="srv-1", name="crm", owner_user_id="user-1")])
    registered = await dispatcher._configure_mcp_server(
        {"action": "register", "name": "crm2", "url": "https://mcp.example.com/sse"}, "user-1")
    updated = await dispatcher._configure_mcp_server(
        {"action": "update", "name": "crm", "settings": {"status": "inactive"}}, "user-1")
    removed = await dispatcher._configure_mcp_server({"action": "remove", "name": "crm"}, "user-1")
    assert all(r.success for r in (registered, updated, removed)), (registered.error, updated.error, removed.error)
    assert calls == [("register", "crm2", "https://mcp.example.com/sse", "user-1"),
                     ("update", "srv-1", "user-1"), ("delete", "srv-1", "user-1")]


@pytest.mark.asyncio
async def test_the_conversation_never_changes_someone_elses_mcp_server(monkeypatch):
    calls = _mcp_endpoints(monkeypatch)
    dispatcher = _mcp_dispatcher([SimpleNamespace(id="srv-1", name="crm", owner_user_id="someone-else")])
    for action in ("update", "remove"):
        result = await dispatcher._configure_mcp_server(
            {"action": action, "name": "crm", "settings": {"status": "inactive"}}, "user-1")
        assert result.success is False and "not found" in result.error, (action, result.error)
    assert calls == []
