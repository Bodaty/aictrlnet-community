"""A buyer who picks a card plan with no Stripe price is told it isn't available, with a reference.

Until 7 Dec 2026 checkout answered "Stripe Price ID not configured for plan '<plan>'. Set
STRIPE_PRICE_<...> in your environment variables.": an operator's instruction, shown to a customer.
Now the buyer gets a sentence and a reference; the log carries the plan and the setting's name under
the same reference, and GET /health/billing (superuser only) names every missing setting.
"""

import logging
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.exceptions import InvalidRequest
from services import stripe_service as stripe_module
from services.stripe_service import StripeService, missing_price_settings

PRICED = dict(
    STRIPE_SECRET_KEY="sk_test_x",
    FRONTEND_URL="http://app.test",
    STRIPE_PRICE_BUSINESS_STARTER="price_starter_m",
    STRIPE_PRICE_BUSINESS_GROWTH="price_growth_m",
    STRIPE_PRICE_BUSINESS_SCALE="price_scale_m",
    STRIPE_PRICE_BUSINESS_STARTER_ANNUAL="price_starter_y",
    STRIPE_PRICE_BUSINESS_GROWTH_ANNUAL="price_growth_y",
    STRIPE_PRICE_BUSINESS_SCALE_ANNUAL="price_scale_y",
)


def _service(**overrides):
    settings = SimpleNamespace(**{**PRICED, **overrides})
    db = MagicMock()
    db.get = AsyncMock(return_value=SimpleNamespace(id="user-1", tenant_id="tenant-1", email="b@x.test"))
    with patch.object(stripe_module, "get_settings", return_value=settings):
        svc = StripeService(db)
    svc._stripe = MagicMock()
    return svc


@pytest.mark.asyncio
@pytest.mark.parametrize("billing_period", ["monthly", "annual"])
async def test_checkout_for_an_unpriced_plan_tells_the_buyer_a_sentence_and_logs_the_setting(
        billing_period, caplog):
    svc = _service(STRIPE_PRICE_BUSINESS_GROWTH="", STRIPE_PRICE_BUSINESS_GROWTH_ANNUAL="")

    with caplog.at_level(logging.ERROR, logger=stripe_module.logger.name):
        with pytest.raises(InvalidRequest) as refused:
            await svc.create_checkout_session("user-1", "business_growth", billing_period)

    answer = str(refused.value)
    match = re.fullmatch(r"This plan isn't available to buy right now \(ref ([0-9a-f]{12})\)", answer)
    assert match, answer
    assert "STRIPE" not in answer and "business_growth" not in answer
    logged = [r.getMessage() for r in caplog.records if match.group(1) in r.getMessage()]
    assert logged and "business_growth" in logged[0] and "STRIPE_PRICE_BUSINESS_GROWTH" in logged[0]
    svc._stripe.checkout.Session.create.assert_not_called()


def test_the_health_report_names_each_missing_setting_and_no_value():
    report = missing_price_settings(SimpleNamespace(**{**PRICED, "STRIPE_PRICE_BUSINESS_SCALE": "",
                                                       "STRIPE_PRICE_BUSINESS_STARTER_ANNUAL": ""}))
    assert report == {
        "missing_settings": ["STRIPE_PRICE_BUSINESS_STARTER_ANNUAL", "STRIPE_PRICE_BUSINESS_SCALE"],
        # Annual falls back to the monthly price, so only a missing monthly price stops a sale.
        "unbuyable_plans": ["business_scale"],
    }
    assert "price_" not in repr(report)


def test_the_health_report_is_clean_when_every_card_plan_is_priced():
    assert missing_price_settings(SimpleNamespace(**PRICED)) == {"missing_settings": [], "unbuyable_plans": []}


def test_without_the_secret_key_no_card_plan_can_be_bought():
    report = missing_price_settings(SimpleNamespace(**{**PRICED, "STRIPE_SECRET_KEY": ""}))
    assert report["missing_settings"] == ["STRIPE_SECRET_KEY"]
    assert report["unbuyable_plans"] == ["business_starter", "business_growth", "business_scale"]
