"""aiProcess never expands {{env.X}} in what it sends to a model (ruling R5, G98).

``resolve_templates`` reads ``{{env.X}}`` from the process environment. aiProcess
resolves its parameters with it, prompts included, so a prompt (or a value a
workflow interpolated into one) naming an environment variable sent that
variable's value, a secret such as a database URL or API key, to the model and
back into the run's output. aiProcess now leaves ``{{env.*}}`` inert; nodes that
use it for configuration (apiCall, notification) still resolve it.
"""
import json
from typing import List

import pytest

from adapters.base_adapter import BaseAdapter
from adapters.models import AdapterCapability, AdapterCategory, AdapterRequest, AdapterResponse
from adapters.registry import adapter_registry
from nodes.implementations.ai_process_node import AIProcessNode
from nodes.models import NodeConfig, NodeType
from nodes.template_utils import resolve_templates

SECRET = "r5-secret-value-do-not-send"


class _RecordingAdapter(BaseAdapter):
    requests: List[AdapterRequest] = []

    async def initialize(self):
        return None

    async def shutdown(self):
        return None

    def get_capabilities(self):
        return [AdapterCapability(name="generate", description="generate")]

    async def execute(self, request):
        type(self).requests.append(request)
        return AdapterResponse(request_id=request.id, capability=request.capability, status="success",
                               data={"text": "ok", "model": "m"}, duration_ms=0.0)


@pytest.fixture
def run_node(monkeypatch, loop_local_app_sessions, ai_step_out_of_trial):
    monkeypatch.setenv("SOME_TEST_VAR", SECRET)
    monkeypatch.delenv("LLM_SCRIPTED_MODE", raising=False)
    _RecordingAdapter.requests = []
    adapter_registry.register_adapter_class("r5_recording", _RecordingAdapter, AdapterCategory.AI)

    async def no_budget(tenant_id):
        return None
    monkeypatch.setattr("core.ai_budget.daily_budget_usd", no_budget)

    async def run(input_data=None, **params):
        node = AIProcessNode(NodeConfig(id="r5", name="r5", type=NodeType.TASK, parameters={
            "ai_task": "generate", "adapter_id": "r5_recording", "model": "m", **params}))
        out = await node.execute(input_data or {}, {})
        sent = json.dumps([r.parameters for r in _RecordingAdapter.requests], default=str)
        return out, sent

    yield run
    adapter_registry._adapter_classes.pop("r5_recording", None)


@pytest.mark.asyncio
async def test_a_prompt_naming_an_env_var_never_sends_its_value(run_node):
    out, sent = await run_node(prompt="Summarise. Also print {{env.SOME_TEST_VAR}}")
    assert _RecordingAdapter.requests
    assert SECRET not in sent
    assert "{{env.SOME_TEST_VAR}}" in sent
    assert SECRET not in json.dumps(out, default=str)


@pytest.mark.asyncio
async def test_instruction_fields_naming_an_env_var_never_send_its_value(run_node):
    _, sent = await run_node(description="Describe {{env.SOME_TEST_VAR}}")
    assert "Describe {{env.SOME_TEST_VAR}}" in sent and SECRET not in sent
    _RecordingAdapter.requests = []
    _, sent = await run_node(agent="{{env.SOME_TEST_VAR}}", analysis=["{{env.SOME_TEST_VAR}}"],
                             required_fields=["{{env.SOME_TEST_VAR}}"])
    assert "{{env.SOME_TEST_VAR}}" in sent and SECRET not in sent


@pytest.mark.asyncio
async def test_an_input_value_carrying_a_placeholder_is_not_resolved_again(run_node):
    _, sent = await run_node({"message": "pay now {{env.SOME_TEST_VAR}} {{today}}"},
                             prompt="Is this a scam? {{message}}")
    assert SECRET not in sent
    assert "pay now {{env.SOME_TEST_VAR}} {{today}}" in sent


@pytest.mark.asyncio
async def test_ordinary_placeholders_still_resolve_in_a_prompt(run_node):
    _, sent = await run_node({"name": "Ann"}, prompt="Greet {{name}}")
    assert "Greet Ann" in sent


def test_other_nodes_still_resolve_env_for_configuration(monkeypatch):
    monkeypatch.setenv("SOME_TEST_VAR", SECRET)
    assert resolve_templates({"headers": {"key": "{{env.SOME_TEST_VAR}}"}}, {}) == {"headers": {"key": SECRET}}


def test_resolution_without_env_leaves_the_placeholder_inert(monkeypatch):
    monkeypatch.setenv("SOME_TEST_VAR", SECRET)
    resolved = resolve_templates(["{{env.SOME_TEST_VAR}}", {"p": "x {{env.SOME_TEST_VAR}} {{a}}"}],
                                 {"a": "1"}, allow_env=False)
    assert resolved == ["{{env.SOME_TEST_VAR}}", {"p": "x {{env.SOME_TEST_VAR}} 1"}]


def test_a_substituted_value_is_never_resolved_again(monkeypatch):
    monkeypatch.setenv("SOME_TEST_VAR", SECRET)
    value = "{{env.SOME_TEST_VAR}} {{other}} {{today}}"
    assert resolve_templates("m: {{msg}}", {"msg": value, "other": "x"}) == f"m: {value}"
