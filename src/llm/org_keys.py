"""An organisation's own LLM API key, for the calls it pays for (G109).

The key is the tenant's encrypted credential for the provider's adapter (``adapter_configs``), named
by the tenant's LLM settings (``api_key_refs[provider]``, saved with ``PUT /llm/org/llm-key``). Only
that reference counts: a shared or platform row never pays for an organisation's call. The key is
returned to the caller that builds the provider client and is never logged.
"""

import logging
import uuid
from typing import Any, Optional

from sqlalchemy import select

from core.failure_counter import FailureCounter
from core.tenant_context import DEFAULT_TENANT_ID
from llm.org_llm_settings import org_key_adapter
from llm.tier_resolver import normalize_provider

logger = logging.getLogger(__name__)

# A key lookup that errored: the call goes ahead on the platform's key (clamped to the default model
# on hosted, and counted against the daily AI budget), so a transient error never breaks a paying
# organisation's calls and the platform's cost stays bounded.
ORG_KEY_LOOKUP_FAILED = FailureCounter(
    "aictrlnet_org_key_lookup_failed_total",
    "Organisation LLM key lookups that errored; the call ran on the platform's key")


def credential_tenant(tenant_id: Optional[str]) -> Optional[str]:
    """The ``adapter_configs.tenant_id`` an organisation's credential is stored under: NULL for
    the default tenant, as the adapter-config service stores it."""
    return None if not tenant_id or tenant_id == DEFAULT_TENANT_ID else tenant_id


def own_credential_filter(tenant_id: Optional[str]):
    from models.adapter_config import UserAdapterConfig

    stored = credential_tenant(tenant_id)
    if stored is None:
        return (UserAdapterConfig.tenant_id.is_(None)) | (UserAdapterConfig.tenant_id == DEFAULT_TENANT_ID)
    return UserAdapterConfig.tenant_id == stored


async def own_key_credential(db, tenant_id: Optional[str], provider: str, ref: Any):
    """The tenant's enabled credential ``ref`` holding its key for ``provider``, or None."""
    from models.adapter_config import UserAdapterConfig

    adapter_type = org_key_adapter(provider)
    if adapter_type is None:
        return None
    try:
        ref_id = uuid.UUID(str(ref))
    except (TypeError, ValueError):
        return None
    return (await db.execute(select(UserAdapterConfig).where(
        UserAdapterConfig.id == ref_id,
        UserAdapterConfig.adapter_type == adapter_type,
        UserAdapterConfig.enabled == True,  # noqa: E712
        own_credential_filter(tenant_id),
    ))).scalar_one_or_none()


def shared_hosted_tenant(tenant_id: Optional[str]) -> bool:
    """True for the hosted service's default tenant, which holds every self-signup: no key saved
    there may pay for any of them."""
    from nodes.template_utils import _shared_tenant_is_many_customers

    return (not tenant_id or tenant_id == DEFAULT_TENANT_ID) and _shared_tenant_is_many_customers()


async def org_api_key(provider: Optional[str], tenant_id: Optional[str]) -> Optional[str]:
    """The organisation's own key for ``provider``, or None when the platform pays.

    None for: no tenant, the hosted shared default tenant, a provider that takes no organisation
    key, or no saved key. A lookup that fails is logged (never the key) and the platform pays.
    """
    provider = normalize_provider(provider)
    if not tenant_id or org_key_adapter(provider) is None or shared_hosted_tenant(tenant_id):
        return None
    try:
        from core.crypto import decrypt_data
        from core.database import bind_session_tenant, get_session_maker
        from llm.org_llm_settings import get_org_llm_settings

        async with get_session_maker()() as db:
            bind_session_tenant(db, tenant_id)
            settings = await get_org_llm_settings(tenant_id, db)
            ref = settings.api_key_refs.get(provider) if settings else None
            if not ref:
                return None
            row = await own_key_credential(db, tenant_id, provider, ref)
            if row is None or not row.credentials:
                logger.warning("Organisation key reference for %s in tenant %s names no credential of "
                               "the tenant; the platform pays", provider, tenant_id)
                return None
            key = (decrypt_data(row.credentials) or {}).get("api_key")
            return key.strip() if isinstance(key, str) and key.strip() else None
    except Exception as exc:
        ORG_KEY_LOOKUP_FAILED.inc()
        logger.warning("Organisation key for %s in tenant %s could not be read (%s); the platform pays",
                       provider, tenant_id, type(exc).__name__)
        return None


class AgentCredentialUnavailable(RuntimeError):
    """An agent is set to pay with a credential that can't: it is gone, disabled, another tenant's,
    or holds another provider's key. Names the agent and the provider, never a key. The call is not
    retried on the organisation's key or the platform's."""

    def __init__(self, agent_name: Optional[str], provider: Optional[str]):
        self.agent_name = agent_name or "this agent"
        self.provider = normalize_provider(provider) or str(provider)
        super().__init__(
            f"Agent '{self.agent_name}' is set to pay with a {self.provider} credential that is missing, "
            "disabled or not its tenant's. An administrator can change it in the agent's settings.")


async def credential_api_key(tenant_id: Optional[str], credential_id: Any, provider: str,
                             agent_name: Optional[str]) -> str:
    """The key held by ``credential_id``, an enabled ``provider`` credential of ``tenant_id``
    chosen for an agent (``options["ai_credential_id"]``). Raises AgentCredentialUnavailable
    otherwise, including on hosted's shared default tenant, where no saved key pays."""
    provider = normalize_provider(provider)
    if not tenant_id or org_key_adapter(provider) is None or shared_hosted_tenant(tenant_id):
        raise AgentCredentialUnavailable(agent_name, provider)
    from core.crypto import decrypt_data
    from core.database import bind_session_tenant, get_session_maker

    async with get_session_maker()() as db:
        bind_session_tenant(db, tenant_id)
        row = await own_key_credential(db, tenant_id, provider, credential_id)
        key = (decrypt_data(row.credentials) or {}).get("api_key") if row is not None and row.credentials else None
    if not isinstance(key, str) or not key.strip():
        raise AgentCredentialUnavailable(agent_name, provider)
    return key.strip()


async def resolve_client_key(provider: str, tenant_id: Optional[str], configured_key: Optional[str],
                             model: Optional[str], credential_id: Optional[str] = None,
                             agent_name: Optional[str] = None):
    """The key and model for a provider client built outside the LLM service, and who pays.

    Returns ``(key, model, paid_by)``. An agent's own credential wins ("agent"), then a key configured
    for the client ("configured"), then the tenant's own organisation key ("org"), each running the
    model asked for. An agent credential that can't pay raises AgentCredentialUnavailable. Otherwise
    the key is None (the client falls back to the platform's), the model is the one the platform's key
    may run on this deployment, and ``paid_by`` is "platform"; raises PlatformModelRefused when that
    model belongs to another provider.
    """
    if credential_id:
        return await credential_api_key(tenant_id, credential_id, provider, agent_name), model, "agent"
    if configured_key:
        return configured_key, model, "configured"
    key = await org_api_key(provider, tenant_id)
    if key:
        return key, model, "org"
    from llm.tier_resolver import platform_model_for_adapter

    return None, platform_model_for_adapter(model, normalize_provider(provider)), "platform"


class OrgKeyCallFailed(RuntimeError):
    """A call on an organisation's own key failed. Names the provider, never the key, and carries
    no provider error text (a provider may echo the key back)."""

    def __init__(self, provider: str):
        self.provider = normalize_provider(provider) or str(provider)
        super().__init__(
            f"The call on your organisation's own {self.provider} key failed. Check the key in "
            "Settings › AI Model Configuration.")
