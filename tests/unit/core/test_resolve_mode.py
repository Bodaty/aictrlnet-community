"""One enforcer: how strictly each limit is enforced, hosted and self-hosted.

Hosted is the Cloud Run service (``get_deployment_type() == "cloud"``). With
PLAN_LIMITS_ENFORCED on it is STRICT for the five limits it enforces (plan D4),
NONE for the rest. With the switch off (the default) hosted behaves as before
Phase C, the same as self-hosted, which keeps what it had before the old
``core.enforcement`` enforcer was deleted. Merging Phase C changes nothing until
the switch is turned on.
"""

import pytest
from fastapi import HTTPException

from core import enforcement_dependency as dep
from core.enforcement_simple import EnforcementMode, LimitExceededException, LimitType, resolve_limit

ENFORCED_ON_HOSTED = {LimitType.WORKFLOWS, LimitType.EXECUTIONS, LimitType.USERS, LimitType.AGENTS,
                      LimitType.ADAPTERS}


@pytest.fixture
def hosted(monkeypatch):
    monkeypatch.delenv("DEPLOYMENT_TYPE", raising=False)
    monkeypatch.setenv("K_SERVICE", "enterprise")
    monkeypatch.setenv("PLAN_LIMITS_ENFORCED", "true")


@pytest.fixture
def hosted_switch_off(monkeypatch):
    monkeypatch.delenv("DEPLOYMENT_TYPE", raising=False)
    monkeypatch.setenv("K_SERVICE", "enterprise")
    monkeypatch.delenv("PLAN_LIMITS_ENFORCED", raising=False)


@pytest.fixture
def self_hosted(monkeypatch):
    monkeypatch.delenv("DEPLOYMENT_TYPE", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.delenv("PLAN_LIMITS_ENFORCED", raising=False)


# What every limit resolved to on hosted before Phase C (and on self-hosted
# still): workflows, executions and adapters unenforced, the rest by edition.
def _before_phase_c(limit_type):
    if limit_type in (LimitType.WORKFLOWS, LimitType.EXECUTIONS, LimitType.ADAPTERS):
        return EnforcementMode.NONE
    return dep._get_enforcement_mode()


@pytest.mark.parametrize("limit_type", list(LimitType))
def test_hosted_is_strict_for_the_five_limits_and_none_for_the_rest(hosted, limit_type):
    expected = EnforcementMode.STRICT if limit_type in ENFORCED_ON_HOSTED else EnforcementMode.NONE
    assert dep.resolve_mode(limit_type) == expected


@pytest.mark.parametrize("limit_type", [LimitType.WORKFLOWS, LimitType.EXECUTIONS, LimitType.ADAPTERS])
def test_self_hosted_never_enforced_workflows_executions_or_adapters(self_hosted, limit_type):
    assert dep.resolve_mode(limit_type) == EnforcementMode.NONE


@pytest.mark.parametrize("edition, mode", [("community", EnforcementMode.SOFT),
                                           ("business", EnforcementMode.STRICT),
                                           ("enterprise", EnforcementMode.STRICT)])
@pytest.mark.parametrize("limit_type", [LimitType.USERS, LimitType.AGENTS])
def test_self_hosted_users_and_agents_follow_the_edition(self_hosted, monkeypatch, edition, mode, limit_type):
    monkeypatch.setenv("AICTRLNET_EDITION", edition)  # get_settings() reads it on every call
    assert dep.resolve_mode(limit_type) == mode


def test_an_explicit_test_deployment_stays_soft_for_what_the_old_enforcer_covered(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_TYPE", "test")
    assert dep.resolve_mode(LimitType.WORKFLOWS) == EnforcementMode.SOFT
    assert dep.resolve_mode(LimitType.EXECUTIONS) == EnforcementMode.SOFT
    assert dep.resolve_mode(LimitType.ADAPTERS) == EnforcementMode.NONE


@pytest.mark.asyncio
async def test_hosted_over_the_workflow_limit_is_402(hosted, monkeypatch):
    seen = {}

    async def over(self, tenant_id, limit_type, increment=0):
        seen.update(mode=self.mode, tenant_id=tenant_id, limit_type=limit_type)
        raise LimitExceededException(limit_type, 100, 100, edition="business_starter")

    monkeypatch.setattr(dep.LicenseEnforcer, "check_limit", over)
    with pytest.raises(HTTPException) as exc:
        await dep.enforce_limit(None, "tenant-a", LimitType.WORKFLOWS)
    assert exc.value.status_code == 402
    assert exc.value.detail["limit_type"] == "workflows"
    assert seen == {"mode": EnforcementMode.STRICT, "tenant_id": "tenant-a", "limit_type": LimitType.WORKFLOWS}


@pytest.mark.asyncio
async def test_self_hosted_workflow_limit_never_reaches_the_enforcer(self_hosted, monkeypatch):
    async def boom(self, **kwargs):
        raise AssertionError("self-hosted must not count workflows")

    monkeypatch.setattr(dep.LicenseEnforcer, "check_limit", boom)
    assert await dep.enforce_limit(None, "tenant-a", LimitType.WORKFLOWS) == {"allowed": True}


@pytest.mark.parametrize("limit_type", list(LimitType))
def test_hosted_with_the_switch_off_is_what_it_was_before_phase_c(hosted_switch_off, limit_type):
    assert dep.resolve_mode(limit_type) == _before_phase_c(limit_type)


@pytest.mark.parametrize("value", ["", "false", "0", "no", "off"])
def test_only_an_explicit_yes_switches_it_on(hosted_switch_off, monkeypatch, value):
    monkeypatch.setenv("PLAN_LIMITS_ENFORCED", value)
    assert dep.resolve_mode(LimitType.WORKFLOWS) == EnforcementMode.NONE


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_type", list(LimitType))
async def test_hosted_with_the_switch_off_never_reads_the_plan(hosted_switch_off, limit_type):
    # None: the pre-Phase C limit path (edition table, the subscription's seat cap).
    assert await resolve_limit(None, "tenant-a", limit_type) is None


@pytest.mark.asyncio
async def test_hosted_with_the_switch_off_never_counts_workflows(hosted_switch_off, monkeypatch):
    async def boom(self, **kwargs):
        raise AssertionError("hosted with the switch off must not count workflows")

    monkeypatch.setattr(dep.LicenseEnforcer, "check_limit", boom)
    assert await dep.enforce_limit(None, "tenant-a", LimitType.WORKFLOWS) == {"allowed": True}


@pytest.mark.parametrize("limit_type", list(LimitType))
def test_the_switch_changes_nothing_on_self_hosted(self_hosted, monkeypatch, limit_type):
    before = dep.resolve_mode(limit_type)
    monkeypatch.setenv("PLAN_LIMITS_ENFORCED", "true")
    assert dep.resolve_mode(limit_type) == before == _before_phase_c(limit_type)
