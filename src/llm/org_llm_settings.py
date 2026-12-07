"""Organization-level LLM settings.

Stores LLM configuration in the tenant.settings["llm"] JSON field,
avoiding the need for a new database table or migration.

Fallback chain: Node-specific → Org default → System default → Error
"""

import logging
from typing import Optional, Dict, List, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from llm.tier_resolver import normalize_provider
from core.exceptions import InvalidRequest

logger = logging.getLogger(__name__)

SETTINGS_KEY = "llm"


class OrgLLMSettings(BaseModel):
    """LLM configuration for an organization/tenant.

    Provider fields are normalized to canonical keys (claude→anthropic, …) on
    construction AND assignment, so legacy tenant blobs and API writes both
    come out canonical.
    """

    model_config = ConfigDict(validate_assignment=True)

    # Provider & model preferences
    preferred_provider: Optional[str] = Field(
        None,
        description="Default LLM provider (ollama, vllm, openai, anthropic, vertex_ai, gemini, deepseek)"
    )
    preferred_model: Optional[str] = Field(
        None,
        description="Default model name (e.g. gpt-4o, claude-sonnet-4-20250514, llama3.1:8b)"
    )
    fallback_provider: Optional[str] = Field(
        None,
        description="Fallback provider if preferred is unavailable"
    )
    fallback_model: Optional[str] = None
    preferred_effort: Optional[Literal["low", "medium", "high", "xhigh", "max"]] = Field(
        None,
        description="Reasoning effort asked of models that take one (Claude), when a step names none"
    )

    # API key references — maps provider name to credential ID (not raw keys)
    api_key_refs: Dict[str, str] = Field(
        default_factory=dict,
        description="Maps provider -> the id of the tenant's credential (adapter_configs) holding its key"
    )

    # Provider whitelist (empty = all allowed)
    allowed_providers: List[str] = Field(
        default_factory=list,
        description="If set, only these providers can be used"
    )

    # Trial mode
    trial_mode: bool = Field(
        True,
        description="When true, org uses system default only (Bodaty pays). Set false after BYOK."
    )

    # Cost controls
    max_cost_per_call: Optional[float] = Field(
        None, description="Max cost in USD per individual LLM call"
    )
    monthly_budget: Optional[float] = Field(
        None, description="Monthly LLM spend cap in USD"
    )
    monthly_call_limit: Optional[int] = Field(
        5000, description="Max LLM calls per month (default trial limit)"
    )

    @field_validator("preferred_provider", "fallback_provider", mode="before")
    @classmethod
    def _normalize_provider_fields(cls, v):
        return normalize_provider(v)

    @field_validator("allowed_providers", mode="before")
    @classmethod
    def _normalize_provider_list(cls, v):
        if isinstance(v, list):
            return [normalize_provider(p) for p in v]
        return v

    @field_validator("api_key_refs", mode="before")
    @classmethod
    def _normalize_key_ref_providers(cls, v):
        if isinstance(v, dict):
            return {normalize_provider(k): val for k, val in v.items()}
        return v

    def has_own_key(self, provider: Optional[str] = None) -> bool:
        """Check if the org has configured their own API key."""
        if provider:
            return normalize_provider(provider) in self.api_key_refs
        return len(self.api_key_refs) > 0

    def public_dict(self) -> Dict[str, Any]:
        """The settings as an API may return them: which providers have a saved key, never the
        credential references themselves."""
        data = self.model_dump()
        data.pop("api_key_refs", None)
        data["api_key_providers"] = sorted(self.api_key_refs)
        data["has_own_key"] = self.has_own_key()
        return data


# Provider -> the adapter whose tenant credential holds the org's own key for it. The adapter is
# the first one ai_process_node routes that provider to (tier_resolver.PROVIDER_TO_ADAPTER)
# that calls the provider with an API key. Providers missing here take no organization key:
# local models (ollama, vllm) need none, and Vertex AI authenticates with a service account.
ORG_KEY_ADAPTERS = {
    "openai": "openai",
    "anthropic": "claude",
    "gemini": "gemini",
    "deepseek": "deepseek",
    "dashscope": "dashscope",
}


def org_key_adapter(provider: Optional[str]) -> Optional[str]:
    """The adapter whose tenant credential holds an org's key for ``provider``, or None."""
    return ORG_KEY_ADAPTERS.get(normalize_provider(provider) or "")


def org_key_credential_name(provider: str) -> str:
    return f"org-llm-{normalize_provider(provider)}"


async def get_org_llm_settings(
    tenant_id: str,
    db: AsyncSession
) -> Optional[OrgLLMSettings]:
    """Read LLM settings from tenant.settings['llm']."""
    from models.tenant import Tenant

    result = await db.execute(
        select(Tenant).where(Tenant.id == tenant_id)
    )
    tenant = result.scalar_one_or_none()
    if not tenant:
        return None

    settings = tenant.settings or {}
    llm_data = settings.get(SETTINGS_KEY)
    if not llm_data:
        # Return defaults — trial mode on, system default
        return OrgLLMSettings()

    return OrgLLMSettings(**llm_data)


async def save_org_llm_settings(
    tenant_id: str,
    llm_settings: OrgLLMSettings,
    db: AsyncSession
) -> OrgLLMSettings:
    """Write LLM settings to tenant.settings['llm']."""
    from models.tenant import Tenant

    result = await db.execute(
        select(Tenant).where(Tenant.id == tenant_id)
    )
    tenant = result.scalar_one_or_none()
    if not tenant:
        raise InvalidRequest(f"Tenant {tenant_id} not found")

    current_settings = dict(tenant.settings or {})

    # Reset semantics: if the incoming settings match the default OrgLLMSettings()
    # exactly (all overrides None, trial_mode default), drop the persisted blob
    # entirely so subsequent GETs return defaults rather than a payload of nulls.
    incoming = llm_settings.model_dump()
    if incoming == OrgLLMSettings().model_dump():
        current_settings.pop(SETTINGS_KEY, None)
        tenant.settings = current_settings
        await db.flush()
        logger.info(f"Reset LLM settings for tenant {tenant_id}")
        return OrgLLMSettings()

    # Don't persist explicit-None fields — they cause confusion on reload
    # (a stored {preferred_provider: None} round-trips back as None even
    # though the *intent* of writing it as None was reset, not "force null").
    current_settings[SETTINGS_KEY] = llm_settings.model_dump(exclude_none=True)
    tenant.settings = current_settings

    await db.flush()
    logger.info(f"Saved LLM settings for tenant {tenant_id}: provider={llm_settings.preferred_provider}, trial={llm_settings.trial_mode}")
    return llm_settings


async def get_tenant_trial_status(
    tenant_id: str,
    db: AsyncSession
) -> bool:
    """Check if tenant is in trial mode (uses system LLM, Bodaty pays)."""
    from models.tenant import Tenant

    result = await db.execute(
        select(Tenant.status).where(Tenant.id == tenant_id)
    )
    row = result.scalar_one_or_none()
    if row == "trial":
        return True

    # Also check LLM settings
    settings = await get_org_llm_settings(tenant_id, db)
    return settings.trial_mode if settings else True
