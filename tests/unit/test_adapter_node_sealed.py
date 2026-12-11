"""Sealed values: a working link an adapter returns never lands in the run's stored data.

``seal_output_keys`` encrypts those keys of the adapter's answer (core.crypto) before the step's output is kept;
``fill_sealed`` decrypts them only while the next call is made, putting each https URL in place of its ``[[name]]``
placeholder in the named parameters. The dry run and every output keep the placeholders.
"""
import json

import pytest

from nodes.implementations.adapter_node import AdapterNode, seal
from nodes.models import NodeConfig, NodeType

RUN = {"tenant_id": "tenant-a", "workflow_instance_id": "exec-1"}
LINKS = {"unsubscribe": "https://leads.example.test/unsubscribe?t=a.b", "delete": "https://leads.example.test/delete?t=c.d"}


def _node(**params):
    return AdapterNode(NodeConfig(name="step", type=NodeType.ADAPTER, parameters=params))


async def test_sealed_output_keys_hold_no_link(monkeypatch):
    node = _node(adapter_id="form_submissions", capability="submit_lead", output_key="lead_store",
                 seal_output_keys=["links"])

    async def call(**kw):
        return {"id": "instant-1", "links": dict(LINKS)}

    monkeypatch.setattr(node, "call_adapter", call)
    out = await node.execute({}, dict(RUN))
    assert out["lead_store"]["id"] == "instant-1" and "$sealed" in out["lead_store"]["links"]
    assert "leads.example.test" not in json.dumps(out)


async def test_fill_sealed_puts_the_links_in_only_for_the_call(monkeypatch):
    sent = {}
    node = _node(adapter_id="email", capability="send_email", output_key="send",
                 parameter_mapping={"body": "copy.body"},
                 params={"list_unsubscribe": "[[unsubscribe]]"},
                 fill_sealed={"from": "lead_store.links", "into": ["body", "list_unsubscribe"]})

    async def call(**kw):
        sent.update(kw["parameters"])
        return {"message_id": "m1"}

    monkeypatch.setattr(node, "call_adapter", call)
    data = {"copy": {"body": "Unsubscribe: [[unsubscribe]]\nDelete: [[delete]]"}, "lead_store": {"links": seal(LINKS, RUN)}}
    out = await node.execute(data, dict(RUN))
    assert sent["body"] == f"Unsubscribe: {LINKS['unsubscribe']}\nDelete: {LINKS['delete']}"
    assert sent["list_unsubscribe"] == LINKS["unsubscribe"]
    assert "leads.example.test" not in json.dumps(out)


async def test_a_dry_run_shows_the_placeholders_not_the_links():
    node = _node(adapter_id="email", capability="send_email", is_dry_run=True, parameter_mapping={"body": "b"},
                 fill_sealed={"from": "s", "into": ["body"]})
    out = await node.execute({"b": "x [[delete]]", "s": seal(LINKS, RUN)}, dict(RUN))
    assert "leads.example.test" not in json.dumps(out) and "[[delete]]" in json.dumps(out)


@pytest.mark.parametrize("data", [
    {"b": "x [[delete]]"},                                                    # nothing sealed to fill from
    {"b": "x [[delete]]", "s": {"links": "plain"}},                           # not a sealed value
    {"b": "x [[delete]] [[confirm]]", "s": seal(LINKS, RUN)},                 # a placeholder left unfilled
    {"b": "x [[delete]]", "s": seal({"delete": "http://insecure.test/x"}, RUN)},   # not https
    {"b": "x [[delete]]", "s": seal({"delete": "https://x.test/\"><script>"}, RUN)},  # unsafe characters
])
async def test_a_fill_that_cant_be_complete_refuses_the_call(monkeypatch, data):
    called = []
    node = _node(adapter_id="email", capability="send_email", parameter_mapping={"body": "b"},
                 fill_sealed={"from": "s", "into": ["body"]}, fail_on_error=False)

    async def call(**kw):
        called.append(kw)
        return {}

    monkeypatch.setattr(node, "call_adapter", call)
    out = await node.execute(data, dict(RUN))
    assert not called and out.get("_failed") is True


# -- L-2 (re-review, 11 Dec 2026): a sealed value opens only in the run and tenant that sealed it, under a key of
# its own, so a credential's ciphertext (same platform key) or another run's sealed links can't be filled in.

def _other_runs_and_foreign_ciphertexts():
    from core.crypto import encrypt_data

    return [
        {"b": "x [[delete]]", "s": seal(LINKS, {**RUN, "workflow_instance_id": "exec-2"})},   # another run
        {"b": "x [[delete]]", "s": seal(LINKS, {**RUN, "tenant_id": "tenant-b"})},            # another tenant
        {"b": "x [[delete]]", "s": {"$sealed": encrypt_data(LINKS)}},                         # the platform key's own
    ]


@pytest.mark.parametrize("case", range(3))
async def test_a_sealed_value_from_elsewhere_refuses_the_call(monkeypatch, case):
    called = []
    node = _node(adapter_id="email", capability="send_email", parameter_mapping={"body": "b"},
                 fill_sealed={"from": "s", "into": ["body"]}, fail_on_error=False)

    async def call(**kw):
        called.append(kw)
        return {}

    monkeypatch.setattr(node, "call_adapter", call)
    out = await node.execute(_other_runs_and_foreign_ciphertexts()[case], dict(RUN))
    assert not called and out.get("_failed") is True


def test_sealing_needs_the_runs_tenant_and_execution():
    with pytest.raises(ValueError):
        seal(LINKS, {"tenant_id": "tenant-a"})
    with pytest.raises(ValueError):
        seal(LINKS, {"workflow_instance_id": "exec-1"})


async def test_a_step_that_would_seal_refuses_before_the_call_without_a_run(monkeypatch):
    called = []
    node = _node(adapter_id="form_submissions", capability="submit_lead", seal_output_keys=["links"],
                 fail_on_error=False)

    async def call(**kw):
        called.append(kw)
        return {"links": dict(LINKS)}

    monkeypatch.setattr(node, "call_adapter", call)
    out = await node.execute({}, {"tenant_id": "tenant-a"})
    assert not called and out.get("_failed") is True
