"""Per-tenant daily AI budget (G96).

A tenant whose ``settings["daily_ai_budget_usd"]`` is set may spend at most that
much on AI in one UTC day. aiProcess checks the budget before every model call
and records each call's cost after it. Spend counts in Postgres
(``daily_counters``, key ``ai_spend_usd``), never Redis, and the check fails
closed: a counter or budget that cannot be read blocks the call, and a spend
that could not be recorded blocks the tenant's AI for the rest of the UTC day
on this instance (only when the tenant is known to have a budget). A tenant with
no budget is never blocked and never counted.

Calls racing past the check together can overshoot the budget by those calls'
cost; limits that must be exact count with ``daily_counters.bump_if_under``.
"""

import json
import logging
import math
import time
from datetime import date
from decimal import Decimal
from typing import Any, Dict, Optional, Tuple

from core import daily_counters
from core.daily_counters import CounterUnavailable

logger = logging.getLogger(__name__)

SETTING_KEY = "daily_ai_budget_usd"
SPEND_KEY = "ai_spend_usd"
_CACHE_TTL_SECONDS = 60.0

# Per million tokens (input, output) for a model with no known price: the highest
# price the Claude adapter lists (claude_adapter.MODEL_PRICES), so an unknown
# model's spend is over- rather than under-counted.
_MAX_PRICE: Tuple[float, float] = (10.0, 50.0)
# Characters per token when a call reports no token counts. English runs about 4;
# 3 over-counts on purpose.
_CHARS_PER_TOKEN = 3

_budget_cache: Dict[str, Tuple[float, Optional[float]]] = {}
_blocked_on: Dict[str, date] = {}
_known_budgeted: Dict[str, bool] = {}


class AIBudgetExceeded(Exception):
    """The tenant's AI budget for today is spent, or cannot be checked."""


def _reset_for_tests() -> None:
    _budget_cache.clear()
    _blocked_on.clear()
    _known_budgeted.clear()


def _parse_budget(raw: Any) -> Optional[float]:
    """None when unset; a non-negative amount when valid; 0 (spend nothing) when set
    to anything else, so a mistyped budget blocks rather than lifts the cap."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        logger.error(f"Tenant setting {SETTING_KEY}={raw!r} is not an amount; treating the budget as 0")
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.error(f"Tenant setting {SETTING_KEY}={raw!r} is not an amount; treating the budget as 0")
        return 0.0
    if math.isnan(value) or value < 0:
        logger.error(f"Tenant setting {SETTING_KEY}={raw!r} is not a valid amount; treating the budget as 0")
        return 0.0
    return value


async def daily_budget_usd(tenant_id: str) -> Optional[float]:
    """The tenant's daily AI budget in USD, or None if it has none.

    Read from ``Tenant.settings`` and cached in this process for 60 s. Raises
    ``CounterUnavailable`` when the tenant row cannot be read."""
    cached = _budget_cache.get(tenant_id)
    if cached and time.monotonic() - cached[0] < _CACHE_TTL_SECONDS:
        return cached[1]
    from sqlalchemy import select
    from models.tenant import Tenant

    try:
        async with daily_counters.tenant_session(tenant_id) as db:
            settings = (await db.execute(
                select(Tenant.settings).where(Tenant.id == tenant_id)
            )).scalar_one_or_none()
    except Exception as e:
        raise CounterUnavailable(f"AI budget for tenant {tenant_id} not read: {e}") from e
    budget = _parse_budget((settings or {}).get(SETTING_KEY))
    _budget_cache[tenant_id] = (time.monotonic(), budget)
    return budget


async def check_budget(tenant_id: str) -> None:
    """Raise ``AIBudgetExceeded`` if the tenant has spent its budget for today, or if
    the budget or today's spend cannot be read."""
    blocked = _blocked_on.get(tenant_id) == daily_counters.utc_today()
    try:
        budget = await daily_budget_usd(tenant_id)
    except CounterUnavailable as e:
        logger.error(f"AI budget check failed closed for tenant {tenant_id}: {e}")
        raise AIBudgetExceeded(f"AI budget for tenant {tenant_id} cannot be checked right now") from e
    _known_budgeted[tenant_id] = budget is not None
    if budget is None:
        if blocked:
            _blocked_on.pop(tenant_id, None)
        return
    if blocked:
        raise AIBudgetExceeded(
            f"AI is paused for tenant {tenant_id} until the next UTC day: a call's cost could not be recorded"
        )
    try:
        spent = await daily_counters.read(tenant_id, SPEND_KEY)
    except CounterUnavailable as e:
        logger.error(f"AI budget check failed closed for tenant {tenant_id}: {e}")
        raise AIBudgetExceeded(f"AI budget for tenant {tenant_id} cannot be checked right now") from e
    if spent >= Decimal(str(budget)):
        raise AIBudgetExceeded(
            f"Daily AI budget of ${budget:.2f} for tenant {tenant_id} is spent (${spent:.4f} today)"
        )


async def record_spend(tenant_id: str, usd: float) -> Decimal:
    """Add a call's cost to the tenant's spend today; returns the new total.

    If it cannot be recorded and the tenant's last successful budget read returned
    an amount, the tenant's AI is blocked on this instance for the rest of the UTC
    day (later checks fail closed); a tenant not known to have a budget is never
    blocked. The cost is returned either way."""
    amount = Decimal(str(usd))
    try:
        return await daily_counters.bump(tenant_id, SPEND_KEY, amount)
    except CounterUnavailable as e:
        if not _known_budgeted.get(tenant_id):
            logger.error(f"AI spend of ${usd} for tenant {tenant_id} not recorded (no known budget): {e}")
            return amount
        logger.error(
            f"AI spend of ${usd} for tenant {tenant_id} not recorded; blocking its AI until the next UTC day: {e}"
        )
        _blocked_on[tenant_id] = daily_counters.utc_today()
        return amount


async def record_platform_spend(tenant_id: Optional[str], usd: float) -> None:
    """Record what the platform paid for a tenant's AI, if the tenant has a daily budget. A budget
    that can't be read is treated as set: the spend is recorded, and a failed record blocks only a
    tenant known to have a budget (record_spend)."""
    if not tenant_id or usd <= 0:
        return
    try:
        budgeted = await daily_budget_usd(tenant_id) is not None
    except CounterUnavailable:
        budgeted = True
    if budgeted:
        await record_spend(tenant_id, usd)


def _tokens(usage: Dict[str, Any]) -> Tuple[int, int]:
    def first(*keys):
        for k in keys:
            v = usage.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                return int(v)
        return 0
    return first("prompt_tokens", "input_tokens"), first("completion_tokens", "output_tokens")


def call_cost_usd(adapter_id: str, request: Any, response: Any) -> float:
    """What one model call cost, in USD.

    - A local model (Ollama, vLLM, llama.cpp) costs nothing.
    - The adapter's own estimate (``response.cost``), when it gives one above 0.
    - Else the call's token counts: priced as the Claude adapter prices the model
      for a Claude model, from ``llm/model_prices`` for a Gemini model, at the highest
      listed price for any other.
    - Else, with no token counts, tokens estimated from the request and response
      text at 3 characters each, at the highest listed price.
    """
    from core.phi_egress import LOCAL_PROVIDERS

    if adapter_id in LOCAL_PROVIDERS:
        return 0.0
    cost = getattr(response, "cost", None)
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost > 0:
        return float(cost)

    data = getattr(response, "data", None)
    data = data if isinstance(data, dict) else {}
    usage = data.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    in_tok, out_tok = _tokens(usage)
    if not (in_tok or out_tok):
        _, out_tok = _tokens({"output_tokens": getattr(response, "tokens_used", None) or usage.get("total_tokens")})
        # an unsplit total is priced entirely at the output rate
    model = str(data.get("model") or (getattr(request, "parameters", None) or {}).get("model") or "")

    if in_tok or out_tok:
        from llm import model_prices

        if model.startswith("claude"):
            from adapters.implementations.ai.claude_adapter import _price_for
            in_price, out_price = _price_for(model)
        else:
            # a Gemini model's cited price, at the non-global rate (the higher one) since the
            # call's endpoint isn't known here; any other model at the highest listed price
            in_price, out_price = (model_prices.price_per_million(model)
                                   or model_prices.provider_price_per_million(model) or _MAX_PRICE)
        return (in_tok * in_price + out_tok * out_price) / 1_000_000

    sent = json.dumps(getattr(request, "parameters", None) or {}, default=str)
    received = json.dumps(data, default=str)
    in_est = math.ceil(len(sent) / _CHARS_PER_TOKEN)
    out_est = math.ceil(len(received) / _CHARS_PER_TOKEN)
    return (in_est * _MAX_PRICE[0] + out_est * _MAX_PRICE[1]) / 1_000_000
