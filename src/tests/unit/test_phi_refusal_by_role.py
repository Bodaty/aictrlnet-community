"""A PHI-egress refusal's detail is for platform superusers and the audit log (11 Dec 2026).

What a run stores, and so what any reader of it sees, is the marker and a fixed sentence; the
refused provider, endpoint and allowlist setting are written to the audit log once. The marker
stays so the loop and parallel nodes still recognise a refusal. Every refusal message is built
from configuration, so the audit detail never holds the step's prompt or input.
"""
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import phi_egress
from core.phi_egress import (
    ALLOWLIST_SETTING,
    PHI_REFUSAL_MARKER,
    PHI_REFUSAL_PUBLIC,
    PHI_REFUSAL_STORED,
    PHIEgressRefused,
    phi_refusal_answer,
)
from nodes.content_refs import scrub_error

AUDIT = "aictrlnet.audit.phi_egress"
SENTINEL = "PATIENT-NOTE-SENTINEL-7f3a"
DETAIL = (f"{PHI_REFUSAL_MARKER} Refusing to send protected health information to model provider "
          f"'openai': it is not in {ALLOWLIST_SETTING} (currently: vllm).")


def test_the_public_text_is_the_decided_sentence():
    assert PHI_REFUSAL_PUBLIC == ("Blocked by your practice's patient-data protections. "
                                  "Contact your administrator.")
    assert PHI_REFUSAL_STORED == f"{PHI_REFUSAL_MARKER} {PHI_REFUSAL_PUBLIC}"


@pytest.mark.parametrize("user", [
    {"id": "u1", "is_superuser": False},
    SimpleNamespace(id="u1", is_superuser=False),
    {"id": "u1"},
    None,
])
def test_anyone_but_a_superuser_gets_the_fixed_text(user):
    answer = phi_refusal_answer(PHIEgressRefused(DETAIL), user)
    assert answer == PHI_REFUSAL_PUBLIC
    for word in ("openai", ALLOWLIST_SETTING, "vllm", "Required"):
        assert word not in answer


@pytest.mark.parametrize("user", [{"id": "u0", "is_superuser": True},
                                  SimpleNamespace(id="u0", is_superuser=True)])
def test_a_superuser_gets_the_detail(user):
    assert phi_refusal_answer(PHIEgressRefused(DETAIL), user) == DETAIL


@pytest.mark.parametrize("workflow_phi", [False, True])
def test_a_stored_refusal_is_the_fixed_text_with_its_marker(workflow_phi):
    assert scrub_error(DETAIL, workflow_phi, "PHIEgressRefused") == PHI_REFUSAL_STORED


def test_other_stored_errors_are_unchanged():
    assert scrub_error("boom", False, "ValueError") == "boom"
    assert scrub_error("boom", True, "ValueError") == "<redacted: ValueError>"


@pytest.mark.asyncio
async def test_a_refused_ai_step_stores_the_fixed_text_and_audits_the_detail(monkeypatch, caplog):
    """End to end through BaseNode.run(): PHI mode on, the step's model not allowlisted. The
    result carries the marker and the fixed text; the audit log has the provider and the setting
    once, and none of the step's prompt or input."""
    from adapters.implementations.ai.openai_adapter import OpenAIAdapter
    from adapters.models import AdapterCategory
    from adapters.registry import adapter_registry
    from nodes.implementations.ai_process_node import AIProcessNode
    from nodes.models import NodeConfig, NodeInstance, NodeStatus, NodeType

    monkeypatch.setenv("AICTRLNET_PHI_MODE", "true")
    monkeypatch.setenv(ALLOWLIST_SETTING, "")
    monkeypatch.setenv("DEFAULT_LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    phi_egress.reset_endpoint_cache()
    executed = []
    monkeypatch.setattr(OpenAIAdapter, "execute", AsyncMock(side_effect=lambda r: executed.append(r)))
    adapter_registry.register_adapter_class("openai", OpenAIAdapter, AdapterCategory.AI, description="openai")

    config = NodeConfig(id="summarise-note", name="Summarise note", type=NodeType.TASK,
                        parameters={"ai_task": "generate", "prompt": f"{SENTINEL} {{{{item.note}}}}"})
    instance = NodeInstance(node_config=config, workflow_instance_id="wf-phi-role",
                            input_data={"item": {"note": SENTINEL}},
                            context={"tenant_id": None, "user_id": "u1"})
    with caplog.at_level(logging.WARNING, logger=AUDIT):
        result = await AIProcessNode(config).run(instance, workflow_variables={})

    assert result.status == NodeStatus.FAILED, result
    assert result.error == PHI_REFUSAL_STORED
    assert executed == []
    audited = [r.getMessage() for r in caplog.records if r.name == AUDIT]
    assert len(audited) == 1, audited
    assert PHI_REFUSAL_MARKER in audited[0] and ALLOWLIST_SETTING in audited[0]
    assert SENTINEL not in audited[0]
