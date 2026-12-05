"""services.workflow_governance: Community saves ungoverned by design; anywhere else, no Q/G/S/M, no save.

5 Dec 2026, Bobby: governance fails closed (.claude/plans/governance-fail-closed.md). Six creation
paths caught every Q/G/S/M exception and saved anyway, and a bare `except ImportError` also hid an
ImportError raised inside Q/G/S/M on Business.
"""

import sys
import types

import pytest

from services import workflow_governance as wg

WF = {"definition": {"nodes": [{"id": "a"}], "edges": []}}


def _install_business(monkeypatch, apply):
    pkg = types.ModuleType("aictrlnet_business")
    services = types.ModuleType("aictrlnet_business.services")
    qgsm = types.ModuleType("aictrlnet_business.services.qgsm")
    qgsm.apply_qgsm_dynamic = apply
    pkg.services = services
    services.qgsm = qgsm
    monkeypatch.setitem(sys.modules, "aictrlnet_business", pkg)
    monkeypatch.setitem(sys.modules, "aictrlnet_business.services", services)
    monkeypatch.setitem(sys.modules, "aictrlnet_business.services.qgsm", qgsm)


@pytest.mark.asyncio
async def test_community_without_the_business_package_saves_unchanged(monkeypatch):
    monkeypatch.setitem(sys.modules, "aictrlnet_business", None)  # import raises ModuleNotFoundError
    assert await wg.apply_governance(WF, context={}, db=None) is WF


@pytest.mark.asyncio
async def test_business_returns_the_governed_workflow(monkeypatch):
    async def apply(workflow, context=None, edition="business", db=None):
        return {"definition": {**workflow["definition"], "metadata": {"qgsm_applied": True}}}

    _install_business(monkeypatch, apply)
    out = await wg.apply_governance(WF, context={}, db=None)
    assert out["definition"]["metadata"]["qgsm_applied"] is True


@pytest.mark.asyncio
async def test_a_qgsm_failure_refuses_the_save(monkeypatch):
    async def apply(*a, **k):
        raise RuntimeError("policy store down")

    _install_business(monkeypatch, apply)
    with pytest.raises(wg.GovernanceUnavailable):
        await wg.apply_governance(WF, context={}, db=None)


@pytest.mark.asyncio
async def test_an_import_error_inside_qgsm_on_business_refuses_the_save(monkeypatch):
    """Only the Business package being absent counts as Community; a module Q/G/S/M itself
    imports going missing is a defect on an edition that has it."""
    import builtins

    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "aictrlnet_business.services.qgsm":
            raise ModuleNotFoundError("No module named 'sklearn'", name="sklearn")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    with pytest.raises(wg.GovernanceUnavailable):
        await wg.apply_governance(WF, context={}, db=None)


@pytest.mark.asyncio
async def test_a_refusal_is_answered_503_on_any_route():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    wg.register_governance_handler(app)

    @app.post("/make")
    async def make():
        raise wg.GovernanceUnavailable(wg.REFUSED_DETAIL)

    response = TestClient(app).post("/make")
    assert response.status_code == 503
    assert response.json() == {"detail": wg.REFUSED_DETAIL}
