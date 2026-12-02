"""Model tier resolution logic for user preferences.

This module provides functions to resolve user model tier preferences with
appropriate fallback logic.
"""

import logging
import os
from typing import Optional, Tuple, List, NamedTuple, Callable, Any
from core.config import Settings
from llm.models import ModelTier

logger = logging.getLogger(__name__)


def get_environment_default_model() -> str:
    """
    Get the environment-configured default LLM model.

    Centralized accessor for DEFAULT_LLM_MODEL: the environment variable wins
    (read per-call so deployments and tests control it), otherwise the single
    source of truth is the core.config Settings field default — this module
    carries no literal of its own.

    Returns:
        The DEFAULT_LLM_MODEL environment variable value, or the
        Settings.DEFAULT_LLM_MODEL field default if not set.
    """
    value = os.environ.get('DEFAULT_LLM_MODEL')
    if value:
        return value
    return Settings.model_fields['DEFAULT_LLM_MODEL'].default


def get_environment_default_provider() -> str:
    """
    Get the provider string for the environment-configured default model.

    Derives the provider from DEFAULT_LLM_MODEL so that services don't need
    to hardcode 'ollama' — they get the right provider for the environment.

    Returns:
        Provider string: 'ollama' locally, 'vertex_ai' on GCP, etc.
    """
    return provider_for_model_name(get_environment_default_model())


# Providers whose calls cost the platform nothing per call: models served by a local or
# platform-run server, and the scripted test model.
PLATFORM_FREE_PROVIDERS = frozenset({"ollama", "vllm", "llamacpp", "scripted"})


def _base_model_name(model: str) -> str:
    name = (model or "").strip().lower()
    return name[: -len("-vertex")] if name.endswith("-vertex") else name


def platform_allowed_model(model: Optional[str]) -> Optional[str]:
    """The model a call may run on the platform's own credentials.

    On hosted (deployment type "cloud") every call to a paid provider (Vertex through the
    service account, or any provider through an environment key) is billed to the
    platform, and an organisation's own keys are not used for calls. So there the
    platform's credentials serve only the system default model: any other model of a paid
    provider is replaced with it. The provider decides, not a catalogue of names, so a
    model name nobody listed can't slip through. Local and platform-run providers keep
    the model they were given, and self-hosted deployments, which pay for their own keys,
    are unchanged.
    """
    from core.config import get_deployment_type
    from llm.model_selection import get_provider_from_model

    if not model or get_deployment_type() != "cloud":
        return model
    if get_provider_from_model(model).value in PLATFORM_FREE_PROVIDERS:
        return model
    default = get_environment_default_model()
    if _base_model_name(model) == _base_model_name(default):
        return model
    logger.warning(
        f"Model {model!r} would be billed to the platform's credentials on hosted; "
        f"running the system default {default!r} instead"
    )
    return default


class PlatformModelRefused(ValueError):
    """The platform's own key may not run this model here, and the model the platform does run
    belongs to another provider."""


def platform_model_for_adapter(model: Optional[str], provider: str) -> Optional[str]:
    """For an adapter of ``provider`` running on the platform's environment key: the model it may
    run (platform_allowed_model). If that model belongs to another provider, the adapter can't run
    it, and the call is refused with what to do instead."""
    allowed = platform_allowed_model(model)
    if allowed == model:
        return model
    if provider_for_model_name(allowed or "") != provider:
        raise PlatformModelRefused(
            f"On this deployment the platform's {provider} key doesn't run {model!r}. "
            f"Save your organisation's own {provider} key in Settings › AI Model Configuration to use it.")
    return allowed


def provider_for_model_name(model: str) -> str:
    """Provider a model name routes to, by the same heuristics the auto-select
    path uses. Pure, so the PHI boot guard can apply it to a Settings value."""
    model_lower = (model or "").lower()
    if model_lower.startswith("scripted:"):
        return "scripted"
    if model_lower.startswith("vllm:"):
        return "vllm"
    if is_ollama_model(model):
        return "ollama"
    if "vertex" in model_lower:
        return "vertex_ai"
    if "gemini" in model_lower:
        return "gemini"
    if "gpt" in model_lower:
        return "openai"
    if "claude" in model_lower:
        return "anthropic"
    if "deepseek" in model_lower:
        return "deepseek"
    if "qwen" in model_lower:
        return "dashscope"
    return "ollama"


# Canonical provider vocabulary. User/org/tenant configs and legacy blobs use
# variant names ("claude", "google"); adapters register under canonical keys.
# Normalize at every boundary that accepts a provider string.
PROVIDER_ALIASES = {
    "claude": "anthropic",
    "google": "gemini",
    "vertex-ai": "vertex_ai",
    "vertexai": "vertex_ai",
    "google-gemini": "gemini",
}

# Canonical provider -> adapter registry candidates, best-first. Single source
# for provider->adapter routing (ai_process_node imports this).
PROVIDER_TO_ADAPTER = {
    "ollama": ["ollama"],
    "vertex_ai": ["llm-service", "vertex_ai", "vertex-ai", "gemini"],
    "gemini": ["llm-service", "gemini", "google-gemini", "vertex_ai"],
    "openai": ["openai"],
    "anthropic": ["claude", "anthropic"],
    "deepseek": ["deepseek"],
    "dashscope": ["dashscope"],
    "vllm": ["vllm"],
}

# A cloud provider's own default model: what a step routed to that provider runs
# when neither the step nor the org names a model. The adapters use the same values.
PROVIDER_DEFAULT_MODELS = {
    # Bobby, 1 Dec 2026: the cheaper current models; prices in llm/model_prices.PROVIDER_PRICES.
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-6.1-terra",
    "deepseek": "deepseek-chat",
}

# Adapter registry key -> the provider whose models it serves. Adapters missing
# here (llm-service, llamacpp, huggingface, scripted) serve whatever the
# deployment runs, so they take the resolved model unchanged.
ADAPTER_PROVIDER = {
    "claude": "anthropic",
    "anthropic": "anthropic",
    "openai": "openai",
    "deepseek": "deepseek",
    "ollama": "ollama",
    "vllm": "vllm",
}


def model_for_adapter(adapter_id: Optional[str], resolved_model: str) -> str:
    """The model to send a step's adapter when the step names none.

    `resolved_model` (org preferred → system default) is kept when the adapter's
    provider serves it. Otherwise: the provider's own default for a cloud
    provider, the balanced tier for Ollama. A vLLM adapter has no default of its
    own, so it is refused with what to set.
    """
    provider = ADAPTER_PROVIDER.get(adapter_id or "")
    if provider is None or provider_for_model_name(resolved_model) == provider:
        return resolved_model
    if provider in PROVIDER_DEFAULT_MODELS:
        return PROVIDER_DEFAULT_MODELS[provider]
    if provider == "ollama":
        return SYSTEM_TIER_DEFAULTS[ModelTier.BALANCED]
    raise ValueError(
        f"The step's adapter is '{adapter_id}' and no {provider} model is set: "
        f"'{resolved_model}' is not one. Set the step's model, the organisation's "
        f"preferred model, or DEFAULT_LLM_MODEL to a '{provider}:' model."
    )


def normalize_provider(name: Optional[str]) -> Optional[str]:
    """Map a provider string to its canonical key (case/whitespace-insensitive).

    Unknown names lowercase and pass through so future providers don't need a
    table entry to keep working. None/empty pass through unchanged.
    """
    if not name:
        return name
    key = name.strip().lower()
    return PROVIDER_ALIASES.get(key, key)


def is_ollama_model(model: str) -> bool:
    """
    Check if a model name indicates an Ollama model (not an API model).

    Ollama models typically have patterns like:
    - llama3.2:1b, llama3.1:8b-instruct-q4_K_M
    - mistral:7b, codellama:13b
    - No provider prefix (gemini-, gpt-, claude-)

    Args:
        model: Model name to check

    Returns:
        True if this appears to be an Ollama model, False if it's an API model
    """
    if (model or "").lower().startswith("scripted:"):
        return False
    if not model:
        return False

    model_lower = model.lower()

    # vLLM is self-hosted but has its own routing prefix — treat as non-Ollama.
    if model_lower.startswith("vllm:"):
        return False

    # API model prefixes/patterns
    api_patterns = [
        'gemini',
        'gpt-',
        'claude',
        'anthropic',
        'vertex',
        'openai',
        'command',  # Cohere models (command, command-light, command-r-plus)
        'cohere',   # Cohere provider prefix
        'deepseek-chat', 'deepseek-reasoner',  # DeepSeek API models
        'qwen-turbo', 'qwen-plus', 'qwen-max', 'qwen-long',  # DashScope API models
    ]

    for pattern in api_patterns:
        if pattern in model_lower:
            return False

    # If no API pattern found, it's likely an Ollama model
    return True


def get_model_for_tier(
    tier: ModelTier,
    user_preferences: Optional[dict] = None
) -> Optional[str]:
    """
    Get the user's preferred model for a specific tier.

    Fallback logic:
    1. If user has configured model for requested tier → use it
    2. If user has configured quality tier model → use it (highest quality fallback)
    3. If user has configured ANY tier model → use it (single model for all)
    4. Return None (caller will use system defaults)

    Args:
        tier: The ModelTier to resolve (FAST, BALANCED, or QUALITY)
        user_preferences: User's preferences dict (from User.preferences JSON column)

    Returns:
        Model name if found in user preferences, None otherwise

    Examples:
        >>> # User has all 3 tiers configured
        >>> prefs = {
        ...     'preferredFastModel': 'llama3.2:1b',
        ...     'preferredBalancedModel': 'llama3.2:3b',
        ...     'preferredQualityModel': 'llama3.1:8b-instruct-q4_K_M'
        ... }
        >>> get_model_for_tier(ModelTier.FAST, prefs)
        'llama3.2:1b'
        >>> get_model_for_tier(ModelTier.QUALITY, prefs)
        'llama3.1:8b-instruct-q4_K_M'

        >>> # User has only quality tier configured (use for all)
        >>> prefs = {'preferredQualityModel': 'llama3.1:8b-instruct-q4_K_M'}
        >>> get_model_for_tier(ModelTier.FAST, prefs)
        'llama3.1:8b-instruct-q4_K_M'

        >>> # User configured same model for all tiers (perfectly valid!)
        >>> prefs = {
        ...     'preferredFastModel': 'llama3.1:8b-instruct-q4_K_M',
        ...     'preferredBalancedModel': 'llama3.1:8b-instruct-q4_K_M',
        ...     'preferredQualityModel': 'llama3.1:8b-instruct-q4_K_M'
        ... }
        >>> get_model_for_tier(ModelTier.BALANCED, prefs)
        'llama3.1:8b-instruct-q4_K_M'
    """
    if not user_preferences:
        return None

    # Map tier enum to preference key
    tier_key_map = {
        ModelTier.FAST: 'preferredFastModel',
        ModelTier.BALANCED: 'preferredBalancedModel',
        ModelTier.QUALITY: 'preferredQualityModel',
    }

    # 1. Check if user has configured model for this specific tier
    tier_key = tier_key_map.get(tier)
    if tier_key and tier_key in user_preferences:
        model = user_preferences[tier_key]
        if model:
            logger.debug(f"Resolved {tier.value} tier to user's {tier_key}: {model}")
            return model

    # 2. Fall back to quality tier (user wants quality everywhere)
    quality_model = user_preferences.get('preferredQualityModel')
    if quality_model:
        logger.debug(f"Resolved {tier.value} tier to user's quality model (fallback): {quality_model}")
        return quality_model

    # 3. Check if user has ANY tier configured (single model for all tiers)
    for tier_key in ['preferredBalancedModel', 'preferredFastModel']:
        if tier_key in user_preferences and user_preferences[tier_key]:
            model = user_preferences[tier_key]
            logger.debug(f"Resolved {tier.value} tier to user's single configured model: {model}")
            return model

    # 4. No user preference found - caller will use system defaults
    logger.debug(f"No user preference found for {tier.value} tier, will use system default")
    return None


def get_model_with_tier_fallback(
    tier: ModelTier,
    user_preferences: Optional[dict] = None,
    system_default: Optional[str] = None
) -> Tuple[str, str]:
    """
    Get model for tier with complete fallback to system defaults.

    This is a convenience function that always returns a valid model by falling
    back to system defaults when no user preference is found.

    Args:
        tier: The ModelTier to resolve
        user_preferences: User's preferences dict
        system_default: System default model (if no user preferences)

    Returns:
        Tuple of (model_name, source) where source is one of:
        - "user_tier_specific": User configured this specific tier
        - "user_quality_fallback": Fell back to user's quality tier
        - "user_single_model": User has single model for all tiers
        - "system_default": Using system default

    Examples:
        >>> prefs = {'preferredFastModel': 'llama3.2:1b'}
        >>> get_model_with_tier_fallback(ModelTier.FAST, prefs)
        ('llama3.2:1b', 'user_tier_specific')

        >>> get_model_with_tier_fallback(ModelTier.BALANCED, prefs)
        ('llama3.2:1b', 'user_single_model')

        >>> get_model_with_tier_fallback(ModelTier.QUALITY, None)
        (<environment default model>, 'system_default')
    """
    if system_default is None:
        system_default = get_environment_default_model()
    if not user_preferences:
        return (system_default, "system_default")

    # Map tier enum to preference key
    tier_key_map = {
        ModelTier.FAST: 'preferredFastModel',
        ModelTier.BALANCED: 'preferredBalancedModel',
        ModelTier.QUALITY: 'preferredQualityModel',
    }

    # 1. Check tier-specific preference
    tier_key = tier_key_map.get(tier)
    if tier_key and tier_key in user_preferences and user_preferences[tier_key]:
        return (user_preferences[tier_key], "user_tier_specific")

    # 2. Fall back to quality tier
    if 'preferredQualityModel' in user_preferences and user_preferences['preferredQualityModel']:
        return (user_preferences['preferredQualityModel'], "user_quality_fallback")

    # 3. Check for any configured tier (single model)
    for check_key in ['preferredBalancedModel', 'preferredFastModel']:
        if check_key in user_preferences and user_preferences[check_key]:
            return (user_preferences[check_key], "user_single_model")

    # 4. System default
    return (system_default, "system_default")


# System-level defaults for each tier
SYSTEM_TIER_DEFAULTS = {
    ModelTier.FAST: "llama3.2:1b",           # ~1-2s per call
    ModelTier.BALANCED: "llama3.2:3b",       # ~3-5s per call
    ModelTier.QUALITY: "llama3.1:8b-instruct-q4_K_M",  # ~20-25s per call
}


def effective_tier_map(available_models: List[str]) -> dict:
    """The model each tier resolves to on this environment when no user, org or
    explicit choice applies (spec §7.1).

    A non-Ollama DEFAULT_LLM_MODEL (self-hosted vLLM, cloud Vertex) answers every
    tier — one resident model. A local Ollama default defers to SYSTEM_TIER_DEFAULTS,
    then to the largest pulled model in the tier, then to the default itself.
    `pulled` is None where the table does not apply.
    """
    from services.conversation_budgets import provider_class_for

    env_default = get_environment_default_model()
    use_table = is_ollama_model(env_default)
    tiers = {}
    for tier in (ModelTier.FAST, ModelTier.BALANCED, ModelTier.QUALITY):
        if not use_table:
            tiers[tier.value] = {"model": env_default, "source": "environment_default", "pulled": None}
            continue
        table = SYSTEM_TIER_DEFAULTS[tier]
        model = get_dynamic_system_default_for_tier(tier, available_models)
        if model == table:
            source = "table"
        elif model:
            source = "discovered"
        else:
            model, source = env_default, "environment_default"
        tiers[tier.value] = {
            "model": model,
            "source": source,
            "table_default": table,
            "pulled": table in available_models,
        }
    return {
        "provider_class": provider_class_for(provider_for_model_name(env_default)),
        "default_model": env_default,
        "tiers": tiers,
    }


def log_tier_map(tier_map: dict) -> None:
    """One `[tier-map]` line at startup; a WARNING per local tier whose table
    default is not pulled (that tier silently runs a bigger, slower model)."""
    tiers = tier_map["tiers"]
    logger.info(
        "[tier-map] class=%s default=%s %s",
        tier_map["provider_class"],
        tier_map["default_model"],
        " ".join(f"{t}={v['model']}({v['source']})" for t, v in tiers.items()),
    )
    for name, t in tiers.items():
        if t["pulled"] is False:
            logger.warning(
                "[tier-map] %s tier default %s is not pulled; using %s. Run `make preflight-models`.",
                name, t["table_default"], t["model"],
            )


async def log_startup_tier_map() -> None:
    """Startup hook for the three lifespans. Bounded and best-effort: an
    unreachable Ollama is reported, never a boot failure."""
    try:
        available: List[str] = []
        if is_ollama_model(get_environment_default_model()):
            import httpx
            from core.config import get_settings

            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(f"{get_settings().OLLAMA_URL}/api/tags")
                    resp.raise_for_status()
                    available = [m["name"] for m in resp.json().get("models", [])]
            except Exception as e:
                logger.warning("[tier-map] Ollama model list unavailable: %s", e)
        log_tier_map(effective_tier_map(available))
    except Exception as e:
        logger.warning("[tier-map] could not resolve the tier map: %s", e)


def get_system_default_for_tier(tier: ModelTier) -> str:
    """
    Get the system default model for a specific tier.

    These are the recommended models for each tier based on performance testing.

    Args:
        tier: The ModelTier to get default for

    Returns:
        Model name for the tier
    """
    return SYSTEM_TIER_DEFAULTS.get(tier, SYSTEM_TIER_DEFAULTS[ModelTier.QUALITY])


_NON_CHAT_MARKERS = ("ocr", "embed", "rerank", "whisper", "vision-only")


def get_dynamic_system_default_for_tier(
    tier: ModelTier,
    available_models: List[str],
) -> Optional[str]:
    """Get best available model for tier when hardcoded default isn't available.

    1. Hardcoded default available → use it
    2. Classify all available models by tier → pick from matching tier
    3. No match → None (caller falls through)
    """
    from llm.model_selection import classify_model_tier, _estimate_model_size_billions

    # Try hardcoded default first
    default = SYSTEM_TIER_DEFAULTS.get(tier)
    if default and default in available_models:
        return default

    # Classify available models and find best match for this tier. Only local
    # chat models with a known size qualify: an unsized name (glm-ocr:latest)
    # classifies as BALANCED by default, and an Ollama `:cloud` model sends the
    # prompt off the machine.
    candidates = []
    for model in available_models:
        lowered = model.lower()
        if lowered.endswith(":cloud") or "-cloud" in lowered or any(k in lowered for k in _NON_CHAT_MARKERS):
            continue
        size = _estimate_model_size_billions(model)
        if size is None:
            continue
        if classify_model_tier(model) == tier:
            candidates.append((model, size))

    if candidates:
        # Pick largest model in tier (best quality within tier)
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    return None


class ModelResolution(NamedTuple):
    """Result of canonical model resolution — model, provider, tier, and WHY."""
    model: str
    provider: str
    tier: ModelTier
    source: str  # explicit | user_tier_preference | user_selected_model | org_preferred | system_default


def resolve_model(
    *,
    explicit_model: Optional[str] = None,
    user_settings: Optional[Any] = None,
    org_settings: Optional[Any] = None,
    tier: Optional[ModelTier] = None,
    is_available: Optional[Callable[[str], bool]] = None,
) -> ModelResolution:
    """Canonical model-selection precedence (Phase 2, model-selection remediation).

    explicit request → user prefs (tier → quality backfill → legacy
    selected_model) → org preferred_model (gated by trial_mode+has_own_key and
    allowed_providers) → system default.

    Pure/sync: availability is the caller's predicate (None = don't gate);
    user_settings/org_settings are duck-typed (UserLLMSettings / OrgLLMSettings)
    so this module gains no imports from llm.org_llm_settings (which imports us).
    """
    from llm.model_selection import classify_model_tier, get_provider_from_model
    from llm.generation import normalize_model_name

    def _usable(m: str) -> bool:
        return is_available is None or is_available(m)

    def _result(model: str, source: str, forced_tier: Optional[ModelTier] = None) -> ModelResolution:
        return ModelResolution(
            model=model,
            provider=get_provider_from_model(model).value,
            tier=forced_tier or classify_model_tier(model),
            source=source,
        )

    if explicit_model:
        return _result(explicit_model, "explicit")

    if user_settings is not None:
        prefs = {
            key: getattr(user_settings, key, None)
            for key in ("preferredFastModel", "preferredBalancedModel", "preferredQualityModel")
        }
        tier_pref = get_model_for_tier(tier or ModelTier.BALANCED, prefs)
        if tier_pref:
            candidate = normalize_model_name(tier_pref)
            if _usable(candidate):
                return _result(candidate, "user_tier_preference", forced_tier=tier)
        legacy = getattr(user_settings, "selected_model", None)
        if legacy:
            candidate = normalize_model_name(legacy)
            if _usable(candidate):
                return _result(candidate, "user_selected_model")

    if org_settings is not None:
        preferred = getattr(org_settings, "preferred_model", None)
        trial = bool(getattr(org_settings, "trial_mode", False))
        has_key = getattr(org_settings, "has_own_key", lambda: False)()
        if preferred and not (trial and not has_key):
            allowed = [normalize_provider(p) for p in (getattr(org_settings, "allowed_providers", None) or [])]
            provider = get_provider_from_model(preferred).value
            if (not allowed or normalize_provider(provider) in allowed) and _usable(preferred):
                return _result(preferred, "org_preferred")

    return _result(get_environment_default_model(), "system_default")
