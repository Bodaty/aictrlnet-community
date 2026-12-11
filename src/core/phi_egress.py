"""PHI egress guard for model providers (HIPAA risk analysis R-04).

Under AICTRLNET_PHI_MODE, a request carrying protected health information may
only reach a model provider the deployment has allowlisted, and a local
provider (Ollama, vLLM) only at a loopback, private or link-local address.
Cloud providers additionally need a BAA recorded. Refusal is an error, never a
silent skip, and never a fallback to another provider.

This module is imported by adapters/base_adapter.py at boot, so it must stay
free of imports from llm.* and adapters.* (a core -> llm -> adapters cycle).
It carries its own copy of the provider alias table for that reason; the R-04
spec pins the copy to llm.tier_resolver.PROVIDER_ALIASES.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import time
from typing import Optional
from urllib.parse import urlsplit


logger = logging.getLogger(__name__)

# Every message starts with this. The exception TYPE does not survive the trip
# from an adapter to a workflow run (base_node stringifies it, ai_process_node
# re-wraps it, the loop node re-raises result.error), so nodes that swallow
# child failures by design recognise a refusal by this string instead.
PHI_REFUSAL_MARKER = "[PHI-EGRESS-REFUSED]"

ALLOWLIST_SETTING = "AICTRLNET_PHI_LLM_PROVIDERS"
BAA_SETTING = "AICTRLNET_PHI_BAA_PROVIDERS"

# Providers served from the deployment's own machine. They need no BAA but
# their endpoint must resolve locally.
LOCAL_PROVIDERS = frozenset({"ollama", "vllm", "llamacpp"})

# Not a model provider: the agent-framework-service container, which forwards
# prompts to whatever providers IT is configured with. Allowlisting it is the
# operator's attestation that that container is configured with allowed
# providers only.
PSEUDO_PROVIDERS = frozenset({"agent-framework"})

# llm.models.ModelProvider minus "custom", plus perplexity (registered as an
# adapter, not in the enum) and the pseudo-provider. Literal so this module
# stays import-light; the spec pins it to the enum.
KNOWN_PROVIDERS = frozenset(
    {
        "ollama",
        "vllm",
        "llamacpp",
        "anthropic",
        "openai",
        "gemini",
        "vertex_ai",
        "huggingface",
        "bedrock",
        "azure_openai",
        "cohere",
        "deepseek",
        "dashscope",
        "perplexity",
    }
) | PSEUDO_PROVIDERS

# Copy of llm.tier_resolver.PROVIDER_ALIASES (see module docstring).
_ALIASES = {
    "claude": "anthropic",
    "google": "gemini",
    "vertex-ai": "vertex_ai",
    "vertexai": "vertex_ai",
    "google-gemini": "gemini",
}

# Names that are local by construction; checked before any DNS so the common
# case never blocks the event loop (adapter construction is synchronous and
# runs inside async node execution).
_STATIC_LOCAL_HOSTS = frozenset({"localhost", "host.docker.internal"})

_CACHE_TTL_SECONDS = 60.0
_endpoint_cache: dict[str, tuple[bool, float]] = {}


class PHIEgressRefused(RuntimeError):
    """A model call would send PHI to a provider not allowed to receive it."""


# What a practice user is told (Bobby, 11 Dec 2026): the refused host, provider and allowlist
# setting go only to platform superusers and the audit log.
PHI_REFUSAL_PUBLIC = (
    "Blocked by your practice's patient-data protections. Contact your administrator."
)
# What a run stores. The marker stays so the loop and parallel nodes still recognise a refusal.
PHI_REFUSAL_STORED = f"{PHI_REFUSAL_MARKER} {PHI_REFUSAL_PUBLIC}"

_audit_logger = logging.getLogger("aictrlnet.audit.phi_egress")


def is_phi_refusal(error) -> bool:
    return isinstance(error, PHIEgressRefused) or PHI_REFUSAL_MARKER in str(error or "")


def phi_refusal_answer(error, current_user) -> str:
    """The refusal as a caller may read it: the detail for a platform superuser, else fixed text."""
    from core.authz import is_superuser

    return str(error) if current_user is not None and is_superuser(current_user) else PHI_REFUSAL_PUBLIC


async def record_phi_refusal(error, *, tenant_id, user_id=None, where: str) -> None:
    """Write a refusal's detail to the audit log, once per exception; a no-op for anything else.

    Every refusal message is built from configuration (provider names, configured endpoints,
    allowlist settings, the FHIR host), never from a prompt or a request body, so the detail is
    safe to keep. Never raises: a refusal is reported to its caller whatever happens here."""
    if not is_phi_refusal(error) or getattr(error, "_phi_refusal_recorded", False):
        return
    if str(error).strip() == PHI_REFUSAL_STORED:
        return  # re-raised from a stored result: the detail was recorded where it was stored
    try:
        error._phi_refusal_recorded = True
    except AttributeError:
        pass
    # Only our own refusal's text is known to be built from configuration. Anything else carrying
    # the marker may hold more (a wrapped message, a step's content), so only its type is kept.
    detail = (str(error)[:1000] if isinstance(error, PHIEgressRefused)
              else f"{PHI_REFUSAL_MARKER} {type(error).__name__} carrying a refusal (detail not kept)")
    if not tenant_id:
        from core.tenant_context import get_current_tenant_id

        tenant_id = get_current_tenant_id()
    _audit_logger.warning("PHI egress refused at %s for tenant %s: %s", where, tenant_id, detail)
    if not tenant_id:
        return
    try:
        from core.database import bind_session_tenant, get_session_maker
        from aictrlnet_business.models.ai_governance_complete import AIAuditLog
    except ImportError:
        return  # Community alone has no audit table; the log line above is the record
    try:
        async with get_session_maker()() as db:
            bind_session_tenant(db, str(tenant_id))
            db.add(AIAuditLog(
                tenant_id=str(tenant_id),
                action="phi_egress_refused",
                user_id=str(user_id) if user_id else None,
                status="refused",
                error_message=detail,
                details={"where": where},
            ))
            await db.commit()
    except Exception as e:  # noqa: BLE001 - the audit row must never mask the refusal
        logger.warning("PHI refusal audit row not written for tenant %s (%s)", tenant_id, type(e).__name__)


def normalize_provider(name: Optional[str]) -> Optional[str]:
    if not name:
        return name
    key = name.strip().lower()
    return _ALIASES.get(key, key)


def parse_provider_list(raw: Optional[str]) -> frozenset[str]:
    """Comma-separated provider names -> canonical, de-duplicated set."""
    if not raw:
        return frozenset()
    return frozenset(
        normalize_provider(part) for part in raw.split(",") if part and part.strip()
    )


def parse_host_list(raw: Optional[str]) -> frozenset[str]:
    """Comma-separated hostnames -> lowercased, de-duplicated set."""
    if not raw:
        return frozenset()
    return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())


def reset_endpoint_cache() -> None:
    _endpoint_cache.clear()


def _is_local_ip(ip: ipaddress._BaseAddress) -> bool:
    return ip.is_loopback or ip.is_private or ip.is_link_local


def resolve_endpoint_addresses(url: str) -> tuple[str, list[str]]:
    """(host, resolved addresses). Empty list when the name does not resolve."""
    host = urlsplit(url if "//" in url else f"//{url}").hostname or ""
    try:
        ipaddress.ip_address(host)
        return host, [host]
    except ValueError:
        pass
    if host in _STATIC_LOCAL_HOSTS:
        return host, []
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError, OSError):
        return host, []
    return host, sorted({info[4][0] for info in infos if info and info[4]})


def is_local_endpoint(url: str) -> bool:
    """True when every address behind the URL's host is loopback, private or
    link-local, or when the host cannot be resolved at all.

    Unresolvable is allowed on purpose: nothing can egress to a name that does
    not resolve (the connection fails on its own), and the compose defaults
    use host.docker.internal, which does not resolve on the host where the
    security specs run. This deliberately differs from the test egress guard
    in tests/smoke_common/egress_guard.py, whose job is to block, and which
    also inspects only the first resolved address; this one inspects all of
    them, so a name with one private and one public record is not local.
    """
    host = urlsplit(url if "//" in url else f"//{url}").hostname or ""
    if not host:
        return False
    if host in _STATIC_LOCAL_HOSTS:
        return True
    try:
        return _is_local_ip(ipaddress.ip_address(host))
    except ValueError:
        pass

    now = time.monotonic()
    cached = _endpoint_cache.get(host)
    if cached and cached[1] > now:
        return cached[0]

    _, addresses = resolve_endpoint_addresses(url)
    if not addresses:
        verdict = True
    else:
        verdict = all(_is_local_ip(ipaddress.ip_address(a)) for a in addresses)
    _endpoint_cache[host] = (verdict, now + _CACHE_TTL_SECONDS)
    return verdict


def _settings(settings=None):
    if settings is not None:
        return settings
    from core.config import get_settings

    return get_settings()


def phi_mode_on(settings=None) -> bool:
    return bool(getattr(_settings(settings), "AICTRLNET_PHI_MODE", False))


def phi_allowed_providers(settings=None) -> frozenset[str]:
    return parse_provider_list(getattr(_settings(settings), ALLOWLIST_SETTING, ""))


def phi_baa_providers(settings=None) -> frozenset[str]:
    return parse_provider_list(getattr(_settings(settings), BAA_SETTING, ""))


def describe_endpoint(url: str) -> str:
    host, addresses = resolve_endpoint_addresses(url)
    if addresses and addresses != [host]:
        return f"'{url}' (host '{host}' resolves to {', '.join(addresses)})"
    return f"'{url}'"


def assert_phi_provider_allowed(
    provider: Optional[str], base_url: Optional[str] = None, *, settings=None
) -> None:
    """Refuse to send PHI to a provider the deployment has not allowlisted.

    No-op unless AICTRLNET_PHI_MODE is on. Raises PHIEgressRefused, whose
    message starts with PHI_REFUSAL_MARKER and names the provider, the setting
    that governs it, what the endpoint resolved to, and what is required.
    """
    settings = _settings(settings)
    if not phi_mode_on(settings):
        return

    canonical = normalize_provider(provider) or "<unknown>"
    allowed = phi_allowed_providers(settings)

    if canonical not in allowed:
        listed = ", ".join(sorted(allowed)) if allowed else "<empty>"
        raise PHIEgressRefused(
            f"{PHI_REFUSAL_MARKER} Refusing to send protected health information "
            f"to model provider '{canonical}': it is not in {ALLOWLIST_SETTING} "
            f"(currently: {listed}). Required: add '{canonical}' to "
            f"{ALLOWLIST_SETTING} (and, for a cloud provider, record its BAA in "
            f"{BAA_SETTING}), or route this work to an allowlisted provider."
        )

    if canonical in LOCAL_PROVIDERS and base_url and not is_local_endpoint(base_url):
        raise PHIEgressRefused(
            f"{PHI_REFUSAL_MARKER} Refusing to send protected health information "
            f"to '{canonical}' at {describe_endpoint(base_url)}: a local provider "
            f"must resolve to a loopback, private or link-local address. Required: "
            f"point '{canonical}' at the on-machine endpoint, or allowlist the "
            f"hosted provider by its own name with a BAA recorded in {BAA_SETTING}."
        )

    if canonical in PSEUDO_PROVIDERS and base_url and not is_local_endpoint(base_url):
        raise PHIEgressRefused(
            f"{PHI_REFUSAL_MARKER} Refusing to send protected health information "
            f"to '{canonical}' at {describe_endpoint(base_url)}: the agent "
            f"framework service must be a container on this deployment. Required: "
            f"a compose-local FRAMEWORK_SERVICE_URL."
        )


def assert_local_service_endpoint(name: str, url: Optional[str], *, settings=None) -> None:
    """For platform-internal hops that are not model providers (the llm-service
    bridge, the MCP server): under PHI mode the target must be local."""
    settings = _settings(settings)
    if not phi_mode_on(settings) or not url:
        return
    if not is_local_endpoint(url):
        raise PHIEgressRefused(
            f"{PHI_REFUSAL_MARKER} Refusing to send protected health information "
            f"to internal service '{name}' at {describe_endpoint(url)}: under PHI "
            f"mode platform services must be local to this deployment. Required: "
            f"a loopback, private or compose-local address."
        )


def phi_boot_problems(settings) -> list[str]:
    """Configuration problems for validate_phi_mode() to report at startup.

    Only meaningful under PHI mode (the caller checks). An empty allowlist
    yields no problems: a PHI deployment that uses no LLM is legitimate, and
    every LLM call then refuses at runtime naming the setting.
    """
    problems: list[str] = []
    allowed = phi_allowed_providers(settings)
    baa = phi_baa_providers(settings)

    for setting_name, names in ((ALLOWLIST_SETTING, allowed), (BAA_SETTING, baa)):
        unknown = sorted(names - KNOWN_PROVIDERS)
        if unknown:
            problems.append(
                f"{setting_name} names unknown provider(s) {', '.join(unknown)}. "
                f"Required: one of {', '.join(sorted(KNOWN_PROVIDERS))}."
            )

    if not allowed:
        return problems

    for name in sorted(allowed - LOCAL_PROVIDERS - PSEUDO_PROVIDERS):
        if name in KNOWN_PROVIDERS and name not in baa:
            problems.append(
                f"{ALLOWLIST_SETTING} allows '{name}', a provider outside this "
                f"deployment, but no BAA is recorded for it. Required: record the "
                f"BAA by adding '{name}' to {BAA_SETTING}, or remove it from "
                f"{ALLOWLIST_SETTING}."
            )

    # Every env name a local provider's endpoint can come from. Ollama has one
    # (OLLAMA_URL, unified in T4d); vLLM still has two precedences
    # (vllm_adapter, llm/generation.py). Checking a URL nothing reads would be
    # a worthless check, so every name that is read is checked.
    endpoint_settings = {
        "ollama": ("OLLAMA_URL",),
        "vllm": ("VLLM_URL", "VLLM_BASE_URL"),
        "llamacpp": ("LLAMACPP_URL",),
    }
    # Ollama and vLLM fall back to a localhost default; llama.cpp has none, so
    # allowlisting it without an endpoint is a deployment that cannot read.
    no_default_endpoint = {"llamacpp"}
    for provider in sorted(allowed & LOCAL_PROVIDERS):
        if provider in no_default_endpoint and not any(
            getattr(settings, name, None) for name in endpoint_settings[provider]
        ):
            problems.append(
                f"{ALLOWLIST_SETTING} allows '{provider}', but "
                f"{' / '.join(endpoint_settings[provider])} is not set. Required: "
                f"the llama-server address on this machine or the clinic network."
            )
        for setting_name in endpoint_settings[provider]:
            url = getattr(settings, setting_name, None)
            if url and not is_local_endpoint(url):
                problems.append(
                    f"{setting_name}={url!r} resolves to a non-local address "
                    f"({describe_endpoint(url)}), but '{provider}' is allowlisted "
                    f"as a LOCAL provider. Required: an endpoint on this machine "
                    f"or the clinic network."
                )

    default_provider = _default_model_provider(settings)
    if default_provider and default_provider not in allowed:
        problems.append(
            f"DEFAULT_LLM_MODEL={getattr(settings, 'DEFAULT_LLM_MODEL', '')!r} "
            f"routes to provider '{default_provider}', which is not in "
            f"{ALLOWLIST_SETTING}; every auto-selected model call would refuse. "
            f"Required: a default model served by an allowlisted provider."
        )
    return problems


def _default_model_provider(settings) -> Optional[str]:
    """Provider DEFAULT_LLM_MODEL routes to, via the canonical resolver.

    Imported lazily: llm.tier_resolver reads Settings at import time and this
    module must not import llm.* at module level.
    """
    model = getattr(settings, "DEFAULT_LLM_MODEL", None)
    if not model:
        return None
    from llm.tier_resolver import provider_for_model_name

    return normalize_provider(provider_for_model_name(model))
