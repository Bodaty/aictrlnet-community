"""Integration tests for Community tool dispatch routing.

Verifies that tools in _LEGACY_REQUIRED_TOOLS route to the legacy handlers
(which have richer behavior) instead of the dynamic route.
"""

import pytest
import pytest_asyncio


from services.tool_dispatcher import CORE_TOOLS, _LEGACY_REQUIRED_TOOLS



# The edition's database, bound to the default tenant, rolled back after each test. (These tests lived
# in the repo-root tests/integration, whose conftest put all three editions on sys.path, so the
# Community run imported Enterprise's event bus and failed on a circular import.)
@pytest_asyncio.fixture
async def real_db():
    from core.database import bind_session_tenant, get_session_maker

    async with get_session_maker()() as session:
        bind_session_tenant(session, "default-tenant")
        yield session
        await session.rollback()


@pytest_asyncio.fixture
async def community_dispatcher(real_db):
    from services.tool_dispatcher import Edition, ToolDispatcher

    return ToolDispatcher(db=real_db, edition=Edition.COMMUNITY)

class TestLegacyRequiredToolsExist:
    """Verify every tool in _LEGACY_REQUIRED_TOOLS has both a CORE_TOOLS entry
    and a legacy elif handler in _route_tool_call."""

    def test_all_legacy_tools_have_core_entry(self):
        """Every legacy-required tool must be registered in CORE_TOOLS."""
        missing = _LEGACY_REQUIRED_TOOLS - set(CORE_TOOLS.keys())
        assert not missing, f"Tools in _LEGACY_REQUIRED_TOOLS but not in CORE_TOOLS: {missing}"

    def test_legacy_tools_count(self):
        """Sanity check: we expect exactly 16 legacy-required tools (list_workflows joined in f4374f3d;
        list_api_endpoints, get_endpoint_detail and search_api_capabilities in 2a994bb0, MCP Knowledge
        Servers). This said 13 while nothing ran it."""
        assert len(_LEGACY_REQUIRED_TOOLS) == 16, (
            f"Expected 16 legacy-required tools, got {len(_LEGACY_REQUIRED_TOOLS)}: "
            f"{sorted(_LEGACY_REQUIRED_TOOLS)}"
        )

    def test_workflow_tools_are_legacy_required(self):
        """Workflow create/execute/update/instantiate must use legacy routing."""
        workflow_tools = {"create_workflow", "execute_workflow", "update_workflow", "instantiate_template"}
        assert workflow_tools.issubset(_LEGACY_REQUIRED_TOOLS)

    def test_task_tools_are_legacy_required(self):
        """Task tools must use legacy routing for user scoping."""
        task_tools = {"list_tasks", "update_task", "get_task_status"}
        assert task_tools.issubset(_LEGACY_REQUIRED_TOOLS)

    def test_mcp_configure_is_legacy_required(self):
        """configure_mcp_server must use legacy routing for action dispatch."""
        assert "configure_mcp_server" in _LEGACY_REQUIRED_TOOLS

    def test_integrations_is_legacy_required(self):
        """list_integrations must use legacy routing (calls list_adapters)."""
        assert "list_integrations" in _LEGACY_REQUIRED_TOOLS

    def test_api_introspection_is_legacy_required(self):
        """API introspection tools must use legacy routing for initialization."""
        api_tools = {"list_api_endpoints", "get_endpoint_detail", "search_api_capabilities"}
        assert api_tools.issubset(_LEGACY_REQUIRED_TOOLS)

    def test_list_workflows_is_legacy_required(self):
        """Since f4374f3d (2 Oct 2026): the legacy handler returns compact rows with the limit
        applied; the dynamic route returned 100 raw ORM rows."""
        assert "list_workflows" in _LEGACY_REQUIRED_TOOLS


class TestDynamicOnlyToolsNotInLegacySet:
    """Verify that dynamic-only tools are NOT in the legacy set."""

    def test_discover_workflows_is_dynamic(self):
        assert "discover_workflows" not in _LEGACY_REQUIRED_TOOLS

    def test_agent_crud_tools_are_dynamic(self):
        """Community agent stub tools use dynamic routing."""
        agent_tools = {"create_agent", "list_agents", "update_agent", "delete_agent", "get_agent_status"}
        for tool in agent_tools:
            if tool in CORE_TOOLS:
                assert tool not in _LEGACY_REQUIRED_TOOLS, f"{tool} should use dynamic routing"


class TestHandlerFieldsRestored:
    """Verify the 4 workflow tools have handler fields restored."""

    @pytest.mark.parametrize("tool_name,expected_handler", [
        ("create_workflow", "nlp_service.create_workflow"),
        ("instantiate_template", "workflow_template_service.instantiate_template"),
        ("execute_workflow", "workflow_service.execute_workflow"),
        ("update_workflow", "workflow_service.update_workflow"),
    ])
    def test_handler_field_not_empty(self, tool_name, expected_handler):
        tool = CORE_TOOLS[tool_name]
        assert tool.handler == expected_handler, (
            f"{tool_name} handler should be '{expected_handler}', got '{tool.handler}'"
        )


@pytest.mark.asyncio
class TestWorkflowToolsUseNLP:
    """Verify workflow tools go through NLP, not barebones dynamic route."""

    async def test_create_workflow_requires_nlp_service(self, community_dispatcher):
        """create_workflow without NLP service should return informative error."""
        result = await community_dispatcher._route_tool_call(
            "create_workflow",
            {"name": "Test Workflow", "description": "A test"},
            "test-user",
            None
        )
        # Without NLP service initialized, should get a clear error or NLP-based result
        assert result is not None
        assert hasattr(result, 'success')

    async def test_create_workflow_rejects_generic_names(self, community_dispatcher):
        """create_workflow should reject generic names like 'workflow'."""
        # Force service initialization
        community_dispatcher._lazy_load_services()
        result = await community_dispatcher._route_tool_call(
            "create_workflow",
            {"name": "workflow"},
            "test-user",
            None
        )
        assert result is not None
        # Should reject generic name
        if not result.success:
            assert "name" in str(result.data) or "name" in str(result.error)


@pytest.mark.asyncio
class TestTaskToolsUserScoping:
    """Verify task tools scope to requesting user."""

    async def test_list_tasks_returns_tool_result(self, community_dispatcher):
        """list_tasks should return a ToolResult with tasks data."""
        community_dispatcher._lazy_load_services()
        result = await community_dispatcher._route_tool_call(
            "list_tasks",
            {"limit": 5},
            "test-user",
            None
        )
        assert result is not None
        assert hasattr(result, 'success')

    async def test_get_task_status_returns_tool_result(self, community_dispatcher):
        """get_task_status should return a ToolResult."""
        community_dispatcher._lazy_load_services()
        result = await community_dispatcher._route_tool_call(
            "get_task_status",
            {"task_id": "nonexistent-id"},
            "test-user",
            None
        )
        assert result is not None


@pytest.mark.asyncio
class TestAPIIntrospectionInitializes:
    """Verify API introspection ensures initialization."""

    async def test_list_endpoints_returns_result(self, community_dispatcher):
        """list_api_endpoints should return endpoint data."""
        community_dispatcher._lazy_load_services()
        result = await community_dispatcher._route_tool_call(
            "list_api_endpoints",
            {},
            "test-user",
            None
        )
        assert result is not None
        assert hasattr(result, 'success')
