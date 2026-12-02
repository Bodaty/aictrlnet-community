"""Gemini model prices, the Vertex locations that serve each model, and its request rules.

The one place a Gemini model's price is written down: the Gemini adapter prices its calls from
it, the per-tenant AI budget (`core/ai_budget.call_cost_usd`) and the LLM service's cost
(`llm/generation.py`) read it. Each price is per 1M tokens in USD, Vertex AI Standard pay-as-you-go
for prompts of up to 200K tokens, with its source and the date it was read. Thinking tokens are
billed as output ("Text output (response and reasoning)").

A model the configured Vertex region doesn't serve is called in the US multi-region ("us"), so
its processing stays in the United States; never on the global endpoint, which may process a
request in any region.
"""
from dataclasses import dataclass
from datetime import date
from typing import Dict, Optional, Tuple

VERTEX_PRICING_URL = "https://cloud.google.com/vertex-ai/generative-ai/pricing"
VERTEX_LOCATIONS_URL = "https://cloud.google.com/vertex-ai/generative-ai/docs/learn/locations"

# The Gemini model the platform uses when DEFAULT_LLM_MODEL names no Gemini model.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Multi-region endpoints keep processing inside the jurisdiction (VERTEX_LOCATIONS_URL,
# "Multi-region endpoints", read 1 Dec 2026).
MULTI_REGION_HOSTS = {"us": "aiplatform.us.rep.googleapis.com", "eu": "aiplatform.eu.rep.googleapis.com"}
FALLBACK_LOCATION = "us"


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens: (input, output) on the global endpoint and on any other endpoint."""
    global_rate: Tuple[float, float]
    regional_rate: Tuple[float, float]
    until: Optional[date] = None  # the last day this price applies; None: until replaced


@dataclass(frozen=True)
class GeminiModel:
    prices: Tuple[Price, ...]
    source: str
    checked: date
    # Vertex locations that serve it; None: every region we run in.
    locations: Optional[frozenset] = None
    # generationConfig.thinkingConfig to send; None: the model's own default.
    thinking: Optional[Dict] = None
    # Gemini 3.6 Flash, 3.5 Flash-Lite and later ignore temperature, top_p and top_k ("will
    # return an error in future model generations") and refuse a request ending with a model turn.
    sampling: bool = True
    trailing_model_turn: bool = True
    # USD per Google Search query a grounded answer runs. Vertex and Gemini API pricing, read
    # 1 Dec 2026: 5,000 queries a month free across Gemini 3 and newer, then $14 per 1,000, each
    # query billed. One call can't know where the month stands, so every query is charged.
    grounding_query_usd: Optional[float] = None


GEMINI_MODELS: Dict[str, GeminiModel] = {
    # Vertex pricing, "Gemini 2.5 Flash": input $0.30, text output $2.50, with no regional rate.
    # Thinking counts against maxOutputTokens and was truncating answers, so it is turned off.
    "gemini-2.5-flash": GeminiModel(
        prices=(Price((0.30, 2.50), (0.30, 2.50)),),
        source=VERTEX_PRICING_URL, checked=date(2026, 12, 1),
        thinking={"thinkingBudget": 0},
    ),
    # Vertex pricing, "Gemini 3.5 Flash-Lite": Global $0.30 / $2.50, Non-global $0.33 / $2.75
    # (non-global pricing for Gemini 3 and later since 1 Jul 2026). Served on global and the us
    # and eu multi-regions, not in a US single region (VERTEX_LOCATIONS_URL). Default thinking
    # level "minimal" (ai.google.dev/gemini-api/docs/whats-new-gemini-3.6).
    "gemini-3.5-flash-lite": GeminiModel(
        prices=(Price((0.30, 2.50), (0.33, 2.75)),),
        source=VERTEX_PRICING_URL, checked=date(2026, 12, 1),
        locations=frozenset({"global", "us", "eu"}),
        sampling=False, trailing_model_turn=False, grounding_query_usd=0.014,
    ),
    # Vertex pricing, "Gemini 3.8 Flash": introductory Global $0.75 / $3.75, Non-global $0.825 /
    # $4.125 through 31 Dec 2026; from 1 Jan 2027 Global $1.50 / $7.50, Non-global $1.65 / $8.25.
    # Served on global and the us and eu multi-regions (VERTEX_LOCATIONS_URL).
    "gemini-3.8-flash": GeminiModel(
        prices=(
            Price((0.75, 3.75), (0.825, 4.125), until=date(2026, 12, 31)),
            Price((1.50, 7.50), (1.65, 8.25)),
        ),
        source=VERTEX_PRICING_URL, checked=date(2026, 12, 1),
        locations=frozenset({"global", "us", "eu"}),
        sampling=False, trailing_model_turn=False, grounding_query_usd=0.014,
    ),
}


def base_model(model: Optional[str]) -> str:
    """The model's own name: without "models/", a publisher path or the "-vertex" suffix."""
    name = (model or "").strip().rsplit("/", 1)[-1]
    return name[: -len("-vertex")] if name.endswith("-vertex") else name


def gemini_model(model: Optional[str]) -> Optional[GeminiModel]:
    return GEMINI_MODELS.get(base_model(model))


def default_gemini_model() -> str:
    """DEFAULT_LLM_MODEL when it names a Gemini model, else DEFAULT_GEMINI_MODEL."""
    from llm.tier_resolver import get_environment_default_model

    name = base_model(get_environment_default_model())
    return name if name.startswith("gemini") else DEFAULT_GEMINI_MODEL


def vertex_location(model: Optional[str], configured: str) -> str:
    """Where to call the model: the configured location if it serves the model, else "us"."""
    entry = gemini_model(model)
    if entry is None or entry.locations is None or configured in entry.locations:
        return configured
    return FALLBACK_LOCATION


def vertex_host(location: str) -> str:
    if location in MULTI_REGION_HOSTS:
        return MULTI_REGION_HOSTS[location]
    if location == "global":
        return "aiplatform.googleapis.com"
    return f"{location}-aiplatform.googleapis.com"


def vertex_model_url(project_id: str, location: str, model: str, method: str) -> str:
    return (f"https://{vertex_host(location)}/v1/projects/{project_id}/locations/{location}"
            f"/publishers/google/models/{base_model(model)}:{method}")


def price_per_million(model: Optional[str], location: str = FALLBACK_LOCATION,
                      on: Optional[date] = None) -> Optional[Tuple[float, float]]:
    """(input, output) USD per 1M tokens for a call in `location` on `on`; None if unpriced."""
    entry = gemini_model(model)
    if entry is None:
        return None
    on = on or date.today()
    price = next((p for p in entry.prices if p.until is None or on <= p.until), entry.prices[-1])
    return price.global_rate if location == "global" else price.regional_rate


def cost_usd(model: Optional[str], input_tokens: int, output_tokens: int,
             location: str = FALLBACK_LOCATION, on: Optional[date] = None) -> Optional[float]:
    """What a call cost; None for a model with no cited price."""
    rate = price_per_million(model, location, on)
    if rate is None:
        return None
    return ((input_tokens or 0) * rate[0] + (output_tokens or 0) * rate[1]) / 1_000_000


def grounding_cost_usd(model: Optional[str], queries: int) -> float:
    """What the Google Search queries a grounded answer ran cost; 0.0 where no price is cited."""
    entry = gemini_model(model)
    if entry is None or entry.grounding_query_usd is None:
        return 0.0
    return max(int(queries or 0), 0) * entry.grounding_query_usd


# ── GEO answer engines ──────────────────────────────────────────────────────────────────────
# The model each GEO answer engine runs and what one call costs, so a scorecard's cost is
# known before a run. Search is the engine's own web search tool, billed per search.

ANTHROPIC_PRICING_URL = "https://docs.anthropic.com/en/docs/about-claude/pricing"
GEMINI_API_PRICING_URL = "https://ai.google.dev/gemini-api/docs/pricing"
OPENAI_PRICING_URL = "https://developers.openai.com/api/docs/pricing"


@dataclass(frozen=True)
class GeoEngine:
    model: str
    input_per_mtok: float
    output_per_mtok: float
    per_search_usd: float
    source: str
    checked: date


GEO_ENGINES: Dict[str, GeoEngine] = {
    # Bobby, 1 Dec 2026: Sonnet 5.5 for the GEO answers. $2 / $10 per MTok; web search $10 per
    # 1,000 searches.
    "claude": GeoEngine("claude-sonnet-5-5", 2.0, 10.0, 0.010, ANTHROPIC_PRICING_URL, date(2026, 12, 1)),
    # The Gemini API (an API key, the global rate): $0.30 / $2.50 per MTok; Google Search
    # grounding $14 per 1,000 queries past 5,000 a month, every query charged here.
    "gemini": GeoEngine("gemini-3.5-flash-lite", 0.30, 2.50, 0.014, GEMINI_API_PRICING_URL, date(2026, 12, 1)),
    # Bobby, 1 Dec 2026 (cost first): gpt-6.1-terra, $1.00 / $5.00 per MTok (Standard). The
    # Responses `web_search` tool: $10 per 1,000 calls, with search content billed as input at
    # the model's rate (it comes back in usage.input_tokens).
    "openai": GeoEngine("gpt-6.1-terra", 1.0, 5.0, 0.010, OPENAI_PRICING_URL, date(2026, 12, 1)),
}


def estimate_geo_call_usd(engine: str, input_tokens: int, output_tokens: int, searches: int) -> float:
    """One GEO answer call's cost on `engine` (raises KeyError for an engine with no cited price)."""
    e = GEO_ENGINES[engine]
    return ((input_tokens or 0) * e.input_per_mtok + (output_tokens or 0) * e.output_per_mtok) / 1_000_000 \
        + max(int(searches or 0), 0) * e.per_search_usd


# ── Provider default models ─────────────────────────────────────────────────────────────────
# USD per 1M tokens (input, output) for the adapter-wide Claude and OpenAI defaults
# (llm/tier_resolver.PROVIDER_DEFAULT_MODELS), read 1 Dec 2026 from the pages cited above.
PROVIDER_PRICES: Dict[str, Tuple[float, float]] = {
    "claude-sonnet-5-5": (2.0, 10.0),   # ANTHROPIC_PRICING_URL
    "gpt-6.1-terra": (1.0, 5.0),        # OPENAI_PRICING_URL, Standard
}


def provider_price_per_million(model: Optional[str]) -> Optional[Tuple[float, float]]:
    return PROVIDER_PRICES.get(base_model(model))
