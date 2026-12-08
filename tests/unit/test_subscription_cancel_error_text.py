"""A failed subscription cancel answers our sentence and a reference, never Stripe's text.

Stripe's error message can carry the subscription id, the customer id or the request id, and it is
Stripe's wording, not ours; it goes to the log by type and reference only.
"""
import logging
import re
from types import SimpleNamespace

import pytest

stripe = pytest.importorskip("stripe")

from api.v1.endpoints import upgrade  # noqa: E402

SECRET = "No such subscription: 'sub_1SECRETxyz' (request req_AbC123)"

pytestmark = pytest.mark.asyncio


class _Db:
    def __init__(self, sub):
        self.sub = sub

    async def execute(self, query):
        return SimpleNamespace(scalar_one_or_none=lambda: self.sub)


@pytest.fixture
def stripe_fails(monkeypatch):
    def fail(*args, **kwargs):
        raise stripe.error.InvalidRequestError(SECRET, param="id")

    monkeypatch.setattr(upgrade, "stripe", stripe)
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe.Subscription, "modify", fail)
    monkeypatch.setattr(stripe.Subscription, "delete", fail)
    monkeypatch.setattr(upgrade, "get_settings", lambda: SimpleNamespace(STRIPE_SECRET_KEY="sk_test_x"))


@pytest.mark.parametrize("immediately", [False, True])
async def test_a_stripe_failure_answers_our_sentence_and_a_reference(stripe_fails, caplog, immediately):
    from fastapi import HTTPException

    sub = SimpleNamespace(stripe_subscription_id="sub_1SECRETxyz", plan_id="business")
    caplog.set_level(logging.ERROR)
    with pytest.raises(HTTPException) as answered:
        await upgrade.cancel_subscription(immediately=immediately,
                                          current_user={"id": "u-1", "tenant_id": "t-a"}, db=_Db(sub))
    assert answered.value.status_code == 400
    match = re.fullmatch(r"Failed to cancel the subscription \(ref ([0-9a-f]{12})\)", answered.value.detail)
    assert match, answered.value.detail
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert match.group(1) in logged and "InvalidRequestError" in logged and "SECRET" not in logged
