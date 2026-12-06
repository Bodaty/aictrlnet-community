"""Only the server's governance writes the Q/G/S/M stamp and the curated PHI marker (G141, security).

Q/G/S/M skips a definition already stamped ``metadata.qgsm_applied``, so a client that sent the stamp
saved an ungoverned definition. Client input drops ``metadata.qgsm_*`` and the ``governance`` marker;
an update keeps the stored stamp rather than the client's.
"""

from services.workflow_identity import with_stored_governance, without_governance_claims

FORGED = {
    "nodes": [{"id": "a"}],
    "governance": "curated_phi",
    "metadata": {"templateId": "t", "qgsm_applied": True, "qgsm_domain": "forged", "note": "kept"},
}


def test_client_claims_to_the_stamp_and_the_marker_are_dropped():
    cleaned = without_governance_claims(FORGED)
    assert cleaned == {"nodes": [{"id": "a"}], "metadata": {"templateId": "t", "note": "kept"}}
    assert FORGED["metadata"]["qgsm_applied"] is True  # the caller's dict is left alone


def test_a_pydantic_definition_and_non_dicts_are_handled():
    class Model:
        def model_dump(self):
            return dict(FORGED)

    assert "governance" not in without_governance_claims(Model())
    assert without_governance_claims(None) is None
    assert without_governance_claims({"nodes": []}) == {"nodes": []}


def test_an_update_keeps_the_stored_stamp_not_the_clients():
    stored = {"nodes": [], "governance": "curated_phi",
              "metadata": {"qgsm_applied": True, "qgsm_domain": "finance"}}
    merged = with_stored_governance(stored, FORGED)
    assert merged["metadata"]["qgsm_domain"] == "finance"
    assert merged["metadata"]["note"] == "kept"
    assert merged["governance"] == "curated_phi"  # the stored marker, not the client's claim


def test_an_update_of_an_unstamped_workflow_carries_no_stamp():
    merged = with_stored_governance({"nodes": [], "metadata": {}}, FORGED)
    assert not any(k.startswith("qgsm_") for k in merged["metadata"])
    assert "governance" not in merged


def test_an_update_without_metadata_leaves_the_merge_to_keep_the_stored_metadata():
    stored = {"nodes": [], "metadata": {"qgsm_applied": True}}
    assert with_stored_governance(stored, {"nodes": [{"id": "b"}]}) == {"nodes": [{"id": "b"}]}


STEP_GOVERNANCE = {"quality": {"q": 1}, "governance": {"g": 1}, "monitoring": {"m": 1}}


def test_client_step_governance_is_dropped():
    cleaned = without_governance_claims({"nodes": [{"id": "a", "metadata": {**STEP_GOVERNANCE, "note": 1}}, "x"]})
    assert cleaned["nodes"] == [{"id": "a", "metadata": {"note": 1}}, "x"]


def test_an_unchanged_step_keeps_the_stored_governance_and_a_new_or_changed_one_does_not():
    stored = {"nodes": [{"id": "a", "type": "task", "metadata": dict(STEP_GOVERNANCE)},
                        {"id": "b", "type": "task", "metadata": dict(STEP_GOVERNANCE)}]}
    forged = {"quality": {"forged": True}, "governance": {"forged": True}, "monitoring": {"forged": True}}
    incoming = {"nodes": [{"id": "a", "type": "task", "metadata": dict(forged)},
                          {"id": "b", "type": "approval", "metadata": dict(STEP_GOVERNANCE)},
                          {"id": "c", "type": "task", "metadata": dict(forged)}]}
    nodes = {n["id"]: n for n in with_stored_governance(stored, incoming)["nodes"]}
    assert nodes["a"]["metadata"] == STEP_GOVERNANCE  # the stored values, not the client's
    assert nodes["b"]["metadata"] == {}  # changed: governed again at the save
    assert nodes["c"]["metadata"] == {}  # new: governed at the save


def test_an_ai_steps_governance_and_the_dynamic_policy_are_claims_too():
    """Q/G/S/M also writes ai_governance on an AI step and the dynamic qgsm_policy; a client can't send either."""
    step = {"id": "a", "metadata": {"ai_governance": {"bias_detection": {"enabled": False}},
                                    "qgsm_policy": {"risk_level": "low"}, "note": 1}}
    assert without_governance_claims({"nodes": [step]})["nodes"] == [{"id": "a", "metadata": {"note": 1}}]
