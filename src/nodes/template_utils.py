"""Template resolution and credential lookup utilities for workflow nodes.

Resolves {{dotted.path}} patterns from a context dict and {{env.VAR}} from
os.environ.  Works recursively on strings, dicts, and lists so it can be
applied to entire parameter trees in one call.

Also resolves user-configured adapter credentials (``resolve_adapter_credentials``)
from the database so workflow nodes honour UI-configured settings.
"""

import logging
import os
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def resolve_templates(value: Any, context: Dict[str, Any], allow_env: bool = True) -> Any:
    """Resolve ``{{path.to.var}}`` placeholders in *value*.

    Supported patterns:
    - ``{{env.VAR}}``        – looked up in ``os.environ``; left as-is when
      *allow_env* is False (text sent to a model must never carry a secret)
    - ``{{today}}`` / ``{{today+Nd}}`` / ``{{today-Nd}}`` – a UTC date (YYYY-MM-DD), N days
      from today; for relative reminders (e.g. a calendar follow-up "3 days out")
    - ``{{dotted.path}}``    – walked through *context* dict/list
    - ``{{simple_key}}``     – top-level key in *context*

    Unresolved placeholders are left as-is so downstream code can still
    detect missing data. Within one call each string is resolved in a single
    pass, so a value substituted by that call is not resolved again by it. A
    caller that resolves the result again (or writes it back into config that
    is resolved later) re-opens it: resolve configured text once, and pass
    ``allow_env=False`` for any later pass over text that may hold upstream data.
    """
    if isinstance(value, str):
        # Relative-date tokens first (they contain +/- which the path regex won't match).
        def _date_replacer(m: "re.Match") -> str:
            from datetime import datetime, timedelta
            sign, num = m.group(1), m.group(2)
            days = (int(num) * (1 if sign == "+" else -1)) if (sign and num) else 0
            return (datetime.utcnow() + timedelta(days=days)).strftime("%Y-%m-%d")

        value = re.sub(r"\{\{today(?:([+-])(\d+)d)?\}\}", _date_replacer, value)

        def _replacer(match: re.Match) -> str:
            path = match.group(1)

            # Environment variable lookup
            if path.startswith("env."):
                if not allow_env:
                    logger.warning(f"Left {match.group(0)} unresolved: environment placeholders are not allowed here")
                    return match.group(0)
                return os.environ.get(path[4:], match.group(0))

            # Walk the dotted path through context
            parts = path.split(".")
            current: Any = context
            for part in parts:
                if isinstance(current, dict):
                    current = current.get(part)
                elif isinstance(current, (list, tuple)) and part.isdigit():
                    idx = int(part)
                    current = current[idx] if idx < len(current) else None
                else:
                    return match.group(0)  # unresolvable
                if current is None:
                    return match.group(0)  # unresolvable
            return str(current)

        return re.sub(r"\{\{(\w+(?:\.\w+)*)\}\}", _replacer, value)

    if isinstance(value, dict):
        return {k: resolve_templates(v, context, allow_env) for k, v in value.items()}

    if isinstance(value, list):
        return [resolve_templates(item, context, allow_env) for item in value]

    return value


# Sentinel tenant the workflow runtime injects when no real org is in scope
# (workflow_execution.py defaults context["tenant_id"] to this). Treated like
# "no tenant" for credential resolution so it falls through to the shared key.
_DEFAULT_TENANT = "default-tenant"


def _scope_credential_session(session, tenant_id: Optional[str], user_id: Optional[str]) -> None:
    """Let a credential lookup see the rows its own filter names, under forced row-level security.

    A lookup by tenant reads as that tenant. A lookup by user (a row the user saved themselves,
    whatever tenant it carries) reads on an admin session: its query matches ``user_id`` exactly,
    so it never returns another user's row, and the running task's tenant may not be the user's
    (an unattended run).
    """
    from core.database import bind_session_tenant

    if tenant_id and tenant_id != _DEFAULT_TENANT:
        bind_session_tenant(session, tenant_id)
    elif user_id and user_id != "system":
        session.info["is_admin"] = True


def _shared_tenant_is_many_customers() -> bool:
    """True on the hosted service, where the default tenant holds every self-signup."""
    from core.config import get_deployment_type
    return get_deployment_type() == "cloud"


def pays_a_model_provider(adapter_type: str) -> bool:
    """True for an adapter whose calls a model provider bills: every adapter in an
    ``implementations.ai`` package, or routed to by a provider, except a local model server."""
    from core.phi_egress import LOCAL_PROVIDERS
    from llm.tier_resolver import PROVIDER_TO_ADAPTER

    if adapter_type in LOCAL_PROVIDERS:
        return False
    if any(adapter_type in ids for ids in PROVIDER_TO_ADAPTER.values()):
        return True
    from adapters.registry import adapter_registry
    adapter_class = adapter_registry.get_adapter_class(adapter_type)
    return adapter_class is not None and ".implementations.ai." in f"{adapter_class.__module__}."


def _platform_row_on_hosted(adapter_type: str, creds: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A 'system' row of a paid model adapter on hosted is the platform's key. The adapter runs it
    only if it limits the platform's key (``PLATFORM_KEY_CLAMPED``), and is told whose key it is;
    any other falls back to its environment key, as it did before the row existed."""
    from adapters.registry import adapter_registry
    from core.platform_shared_rows import PLATFORM_KEY

    if not _shared_tenant_is_many_customers() or not pays_a_model_provider(adapter_type):
        return creds
    if getattr(adapter_registry.get_adapter_class(adapter_type), "PLATFORM_KEY_CLAMPED", False):
        return {**creds, PLATFORM_KEY: True}
    logger.warning(
        f"The platform's saved key for adapter '{adapter_type}' is not used on hosted: the adapter "
        f"doesn't limit the platform's key, so it falls back to its environment key"
    )
    return None


async def get_adapter_credentials_for_tenant(
    adapter_type: str, tenant_id: Optional[str], user_id: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Resolve adapter credentials scoped to a tenant (GEO Phase B2 tiered model).

    Resolution order:
      1. The org's own row (``tenant_id`` matches the tenant) — their key,
         their billing. On a self-hosted install the default tenant is the one
         organisation, so a default-tenant row is its own.
      2. The platform's shared row (``tenant_id = 'system'``, saved by a platform
         superuser, ac1tn2rl3s4 — the Bodaty free-tier key). On hosted, a paid model
         adapter's row is marked as the platform's key, or skipped if the adapter
         doesn't limit that key (``_platform_row_on_hosted``).
      3. ``None`` — the adapter falls back to its env key (e.g. PERPLEXITY_API_KEY).

    It never returns another tenant's row: each step matches one tenant id, and
    forced row-level security hides every other. Falls back gracefully (returns
    None) on any error.

    On the hosted service every self-signup shares the default tenant, so a
    default-tenant row is some other customer's saved key. There, a
    default-tenant caller resolves only rows ``user_id`` saved itself (the
    running user, or the workflow owner for unattended runs), with no shared
    fallback.
    """
    if (not tenant_id or tenant_id == _DEFAULT_TENANT) and _shared_tenant_is_many_customers():
        if not user_id or user_id == "system":
            # Scheduled and triggered runs carry no owner yet, so there is no one
            # whose saved key may be used. The adapter falls back to its env key
            # (the platform's own, as for any user without a saved key); one with
            # no env key fails downstream.
            logger.warning(
                f"No run-as owner for an unattended run on the shared hosted tenant: "
                f"saved credentials for adapter '{adapter_type}' are not used"
            )
            return None
        return await get_adapter_credentials_for_user(adapter_type, user_id)

    try:
        from core.database import get_session_maker
        from models.adapter_config import UserAdapterConfig
        from core.crypto import decrypt_data
        from sqlalchemy import select

        async def _load(session, tenant_filter):
            query = (
                select(UserAdapterConfig)
                .where(
                    UserAdapterConfig.adapter_type == adapter_type,
                    UserAdapterConfig.enabled == True,
                    tenant_filter,
                )
                .order_by(UserAdapterConfig.updated_at.desc())
                .limit(1)
            )
            config = (await session.execute(query)).scalar_one_or_none()
            if config and config.credentials:
                return decrypt_data(config.credentials)
            return None

        from core.database import bind_session_tenant
        from core.platform_shared_rows import SYSTEM_TENANT

        async with get_session_maker()() as session:
            # Read as the tenant asked about, whoever's task this is (a background run's
            # context may name another tenant); its own rows and the platform's are visible.
            own_tenant = tenant_id or _DEFAULT_TENANT
            bind_session_tenant(session, own_tenant)
            # 1. The tenant's own key. On a self-hosted install the default tenant is the one
            # organisation, so its rows are its own too.
            creds = await _load(session, UserAdapterConfig.tenant_id == own_tenant)
            if creds:
                logger.info(
                    f"Loaded tenant '{own_tenant}' credentials for adapter '{adapter_type}'"
                )
                return creds
            # 2. The platform's shared key: a 'system' row, which only a platform superuser
            # saves (ac1tn2rl3s4), never another tenant's.
            creds = await _load(session, UserAdapterConfig.tenant_id == SYSTEM_TENANT)
            if creds:
                logger.info(
                    f"Loaded shared (free-tier) credentials for adapter '{adapter_type}'"
                )
                return _platform_row_on_hosted(adapter_type, creds)

    except Exception as exc:
        logger.debug(
            f"Could not load tenant credentials for '{adapter_type}'/'{tenant_id}': {exc}"
        )

    return None


async def get_tenant_secret(
    adapter_type: str, name: str, tenant_id: Optional[str], user_id: Optional[str]
) -> Optional[Dict[str, Any]]:
    """A secret the running tenant saved itself, by name; never a shared or deployment one.

    A workflow author names the secret, so the lookup must not reach anything the author's
    tenant doesn't own: not the deployment-wide credential store, not a shared (NULL-tenant)
    row, not another tenant's row. In a tenant of its own, it is that tenant's row. On the
    default tenant, which on the hosted service holds every self-signup, it is only a row the
    running user (or an unattended run's owner) saved. Returns None when there is none.
    """
    from sqlalchemy import select

    from core.crypto import decrypt_data
    from core.database import get_session_maker
    from models.adapter_config import UserAdapterConfig

    if tenant_id and tenant_id != _DEFAULT_TENANT:
        owner = UserAdapterConfig.tenant_id == tenant_id
    elif user_id and user_id != "system":
        owner = UserAdapterConfig.user_id == str(user_id)
    else:
        return None
    async with get_session_maker()() as session:
        _scope_credential_session(session, tenant_id, user_id)
        config = (await session.execute(
            select(UserAdapterConfig).where(
                UserAdapterConfig.adapter_type == adapter_type,
                UserAdapterConfig.name == name,
                UserAdapterConfig.enabled == True,  # noqa: E712
                owner,
            ).order_by(UserAdapterConfig.updated_at.desc()).limit(1)
        )).scalar_one_or_none()
    if config is None or not config.credentials:
        return None
    return decrypt_data(config.credentials)


async def tenant_has_own_adapter_credentials(adapter_type: str, tenant_id: Optional[str]) -> bool:
    """True when the tenant itself saved an enabled credential for this adapter type: its
    key, its billing. A shared row, or the default tenant on a hosted service where that
    tenant holds many customers, is not the tenant's own."""
    if not tenant_id or tenant_id == _DEFAULT_TENANT:
        return False
    try:
        from sqlalchemy import select

        from core.database import get_session_maker
        from models.adapter_config import UserAdapterConfig

        async with get_session_maker()() as session:
            _scope_credential_session(session, tenant_id, None)
            row = (await session.execute(
                select(UserAdapterConfig.id).where(
                    UserAdapterConfig.adapter_type == adapter_type,
                    UserAdapterConfig.enabled == True,  # noqa: E712
                    UserAdapterConfig.tenant_id == tenant_id,
                ).limit(1)
            )).first()
        return row is not None
    except Exception as exc:
        logger.warning(f"Could not check tenant '{tenant_id}' credentials for '{adapter_type}': {exc}")
        return False


async def get_adapter_credentials_for_user(
    adapter_type: str, user_id: Optional[str]
) -> Optional[Dict[str, Any]]:
    """Resolve adapter credentials the *user* configured themselves — no shared fallback.

    Outbound-send gates (adapter node ``fallback_adapter_id``, notification
    ``dry_run_if_unconnected``) must only fire on a credential row the running
    user (or workflow owner) explicitly configured. The tenant-scoped getter is
    the wrong test for that on multi-tenant SaaS: every self-serve signup shares
    DEFAULT_TENANT, so its shared-row fall-through would let one stored email
    credential send on behalf of every tenant. Returns ``None`` when the user
    owns no enabled row — callers dry-run.
    """
    if not user_id:
        return None
    try:
        from core.database import get_session_maker
        from models.adapter_config import UserAdapterConfig
        from core.crypto import decrypt_data
        from sqlalchemy import select

        async with get_session_maker()() as session:
            _scope_credential_session(session, None, user_id)
            query = (
                select(UserAdapterConfig)
                .where(
                    UserAdapterConfig.adapter_type == adapter_type,
                    UserAdapterConfig.enabled == True,
                    UserAdapterConfig.user_id == str(user_id),
                )
                .order_by(UserAdapterConfig.updated_at.desc())
                .limit(1)
            )
            config = (await session.execute(query)).scalar_one_or_none()
            if config and config.credentials:
                logger.info(
                    f"Loaded user-owned credentials for adapter '{adapter_type}'"
                )
                return decrypt_data(config.credentials)

    except Exception as exc:
        logger.debug(
            f"Could not load user credentials for '{adapter_type}'/'{user_id}': {exc}"
        )

    return None


def resolve_send_fallback_user(context: Optional[Dict[str, Any]]) -> Optional[str]:
    """The identity whose own credentials may satisfy an outbound-send fallback.

    The interactive user when there is one; the workflow owner for unattended
    ("system") runs — the same run-as-owner rule oauth2 resolution uses.
    """
    ctx = context or {}
    user_id = ctx.get("user_id")
    if user_id and user_id != "system":
        return user_id
    return ctx.get("workflow_owner_id") or ctx.get("owner_id")


class CredentialsUnavailable(Exception):
    """An adapter's credentials could not be resolved.

    ``connected`` distinguishes "this OAuth integration isn't connected (yet)" — which a
    workflow may legitimately treat as a dry-run fallback — from a hard config error.
    """

    def __init__(self, message: str, *, connected: bool = False):
        super().__init__(message)
        self.connected = connected


async def resolve_adapter_credentials(
    adapter_type: str,
    adapter_class: Any = None,
    *,
    tenant_id: Optional[str] = None,
    user_id: Optional[str] = None,
    owner_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve an adapter's credentials by its declared auth type.

    Auth type is read from the adapter class attribute ``AUTH_TYPE`` (default ``"api_key"``):
      - ``api_key`` → existing per-tenant lookup (UserAdapterConfig). UNCHANGED behaviour for
        every adapter that doesn't opt into another type: returns {} when none is stored so the
        adapter falls back to its env key exactly as before, and never raises.
      - ``oauth2`` → a per-user OAuth access token (refreshed) from the token manager, flattened
        with its account_metadata (e.g. QuickBooks ``realm_id``). Provider is read from the
        class attribute ``OAUTH_PROVIDER``.

    Scope is deliberately a policy HERE, not in the adapters: this takes both ``tenant_id`` and
    ``user_id`` (+ ``owner_id`` for unattended runs). Today oauth2 resolves per-user (``user_id``,
    falling back to ``owner_id`` when a workflow runs as "system"); moving to workspace-scoped
    connections later is a change in THIS function, not in any adapter. Raises
    ``CredentialsUnavailable(connected=False)`` when an oauth2 integration isn't connected.
    """
    auth_type = getattr(adapter_class, "AUTH_TYPE", "api_key") if adapter_class else "api_key"

    if auth_type != "oauth2":
        # api_key (default): per-tenant resolution; never raises. The user (or the
        # owner of an unattended run) scopes it where the default tenant is shared.
        run_as = user_id if (user_id and user_id != "system") else owner_id
        return await get_adapter_credentials_for_tenant(adapter_type, tenant_id, run_as) or {}

    # oauth2: per-user fresh token, with run-as-owner fallback for unattended/system runs.
    provider = getattr(adapter_class, "OAUTH_PROVIDER", None) or adapter_type
    effective_user = user_id if (user_id and user_id != "system") else owner_id
    if not effective_user:
        raise CredentialsUnavailable(
            f"{adapter_type}: no user to resolve an OAuth token for "
            f"(unattended run with no workflow owner).",
            connected=False,
        )
    try:
        # Business-only service; optional import keeps Community-only deployments clean.
        from aictrlnet_business.services.oauth_token_manager import (
            OAuthNotConnected,
            OAuthRefreshFailed,
            OAuthTokenManager,
        )
    except Exception as exc:  # community-only: no OAuth integrations available
        raise CredentialsUnavailable(
            f"{adapter_type}: OAuth integrations require the Business edition ({exc}).",
            connected=False,
        )

    from core.database import bind_session_tenant, get_session_maker
    from core.tenant_binding import tenant_of_user
    from core.tenant_context import get_tenant_id_or_none

    # The token's user, account and provider rows are the user's tenant's: bind it,
    # whoever calls (a run, a request, or a trigger poll with no tenant context).
    token_tenant = tenant_id or get_tenant_id_or_none() or await tenant_of_user(effective_user)
    async with get_session_maker()() as session:
        if token_tenant:
            bind_session_tenant(session, token_tenant)
        try:
            tok = await OAuthTokenManager(session).get_fresh_token(effective_user, provider)
        except (OAuthNotConnected, OAuthRefreshFailed) as exc:
            raise CredentialsUnavailable(str(exc), connected=False) from exc

    creds: Dict[str, Any] = {"access_token": tok["access_token"]}
    if tok.get("email"):
        creds["email"] = tok["email"]
    # Flatten account_metadata (e.g. QuickBooks realm_id) to the top level.
    creds.update(tok.get("account_metadata") or {})
    return creds
