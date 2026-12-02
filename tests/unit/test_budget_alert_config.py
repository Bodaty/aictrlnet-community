"""A budget alert takes only what is evaluated, and a save that fails says so.

POST /platform-integration/cost/budget-alert answered "Budget alert configuration saved" when the
save raised, and nothing was ever stored. Per-execution limits and notification channels were
accepted, but nothing enforces or sends them.
"""
import pytest
from pydantic import ValidationError

def test_settings_nothing_acts_on_are_refused_by_name():
    from schemas.platform_integration import BudgetAlertConfig

    with pytest.raises(ValidationError, match="per_execution_limit, notification_channels .*not supported"):
        BudgetAlertConfig(monthly_limit=100, per_execution_limit=5, notification_channels=["email"])


@pytest.mark.parametrize("config", [
    {"monthly_limit": 0},
    {"monthly_limit": 100, "daily_limit": -1},
    {"monthly_limit": 100, "alert_thresholds": [0.5, 1.5]},
    {"monthly_limit": 100, "colour": "red"},
])
def test_limits_and_thresholds_out_of_range_are_refused(config):
    from schemas.platform_integration import BudgetAlertConfig

    with pytest.raises(ValidationError):
        BudgetAlertConfig(**config)


@pytest.mark.asyncio
async def test_a_save_that_fails_is_an_error_not_saved():
    from fastapi import HTTPException

    from api.v1.platform_integration import create_budget_alert
    from schemas.platform_integration import BudgetAlertConfig

    class _Failing:
        info = {}

        def in_transaction(self):
            return False

        async def execute(self, *args, **kwargs):
            raise ConnectionError("database unavailable")

        async def rollback(self):
            pass

    with pytest.raises(HTTPException) as refused:
        await create_budget_alert(BudgetAlertConfig(monthly_limit=100),
                                  current_user={"id": "u-1", "tenant_id": "t-a"}, db=_Failing())
    assert refused.value.status_code == 500 and "not saved" in refused.value.detail


class _Session:
    def __init__(self, bound, in_transaction):
        self.info = {} if bound is None else {"tenant_id": bound}
        self._in_transaction = in_transaction

    def in_transaction(self):
        return self._in_transaction

    async def rollback(self):
        pass


@pytest.mark.parametrize("bound, in_transaction", [
    ("t-other", True),          # in a transaction for another tenant
    (None, True),               # in a transaction with no tenant bound: default-tenant
    (object(), False),          # a tenant that isn't a tenant id
])
def test_a_session_not_bound_to_the_caller_is_refused(bound, in_transaction):
    from services.platform_cost_optimizer import PlatformCostOptimizer, SessionTenantConflict

    db = _Session(bound, in_transaction)
    with pytest.raises(SessionTenantConflict):
        PlatformCostOptimizer(db)._bind_to("t-a")
    assert db.info.get("tenant_id") is bound


@pytest.mark.parametrize("bound", [None, "t-a", "t-other"])
def test_a_session_outside_a_transaction_is_bound_to_the_caller(bound):
    from services.platform_cost_optimizer import PlatformCostOptimizer

    db = _Session(bound, in_transaction=False)
    PlatformCostOptimizer(db)._bind_to("t-a")
    assert db.info["tenant_id"] == "t-a"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["create_budget_alert", "get_budget_status"])
async def test_a_refused_session_is_a_conflict_not_a_server_error(endpoint):
    from fastapi import HTTPException

    import api.v1.platform_integration as api
    from schemas.platform_integration import BudgetAlertConfig

    args = {"current_user": {"id": "u-1", "tenant_id": "t-a"}, "db": _Session("t-other", True)}
    if endpoint == "create_budget_alert":
        args["budget_config"] = BudgetAlertConfig(monthly_limit=100)
    with pytest.raises(HTTPException) as refused:
        await getattr(api, endpoint)(**args)
    assert refused.value.status_code == 409 and "not bound to your tenant" in refused.value.detail
