"""Scopes for REST requests made with an API key or an OAuth2 access token.

A key or token's scopes narrow what its user may do, as on the MCP tool path
(``mcp_server.tool_executor``). A browser session (a JWT) is not scope-limited.

One place declares what each REST route needs, from the same taxonomy as MCP
(``mcp_server.scopes``): ``read:x`` for GET/HEAD/OPTIONS and ``write:x`` for every
other method, by resource prefix, with exact-route overrides where a route
differs from its prefix. A route that no entry covers is closed to keys and
tokens, so a new router never becomes reachable by a key by accident.

The legacy ``read:all`` / ``write:all`` scopes still reach every read / write
route here: OAuth2 client_credentials tokens requested without a scope are
issued ``read:all`` (``oauth2_v2.py``), and over REST every token reached
everything before this check existed.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

from fastapi import HTTPException, Request, status

from mcp_server.scopes import expand_legacy

API = "/api/v1"

# Any valid key or token may call these: who am I, and the MCP transport, which
# checks each tool's scopes itself (``tool_executor.execute_tool``).
ANY_TOKEN = "any"

_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# (prefix, read scope, write scope). None closes that half to keys and tokens.
# Longest prefix wins; a prefix covers itself and everything under it.
PREFIX_SCOPES: Sequence[Tuple[str, Optional[str], Optional[str]]] = (
    # Workflows, templates, tasks
    (f"{API}/workflows", "read:workflows", "write:workflows"),
    (f"{API}/workflow-templates", "read:templates", "write:templates"),
    (f"{API}/workflow-templates-business", "read:templates", "write:templates"),
    (f"{API}/nlp", "read:workflows", "write:workflows"),
    (f"{API}/tasks", "read:tasks", "write:tasks"),
    (f"{API}/quality", "read:workflows", "write:quality"),
    (f"{API}/data-quality", "read:workflows", "write:quality"),
    # Approvals, notifications, conversations
    (f"{API}/approvals", "read:approvals", "write:approvals"),
    (f"{API}/approver-roles", "read:approvals", "write:approvals"),
    (f"{API}/notifications", "read:notifications", "write:notifications"),
    (f"{API}/conversation", "read:conversations", "write:conversations"),
    (f"{API}/channels", "read:conversations", "write:conversations"),
    # Adapters, self-extending, platforms
    (f"{API}/adapters", "read:adapters", "write:adapters"),
    (f"{API}/adapter-config", "read:adapters", "write:adapters"),
    (f"{API}/integrations", "read:adapters", "write:adapters"),
    (f"{API}/bridge", "read:adapters", "write:adapters"),
    (f"{API}/generated-adapters", "read:self_extending", "write:self_extending"),
    (f"{API}/platform-integration", "read:adapters", "write:platforms"),
    (f"{API}/platform-integration/credentials", "read:credentials", "write:credentials"),
    # Agents
    (f"{API}/agents", "read:agents", "write:agents"),
    (f"{API}/unified-agents", "read:agents", "write:agents"),
    (f"{API}/agent_registry", "read:agents", "write:agents"),
    (f"{API}/agent-registry-metrics", "read:agents", "write:agents"),
    (f"{API}/agent-execution", "read:agents", "write:agents"),
    (f"{API}/agent-orchestration", "read:agents", "write:agents"),
    (f"{API}/ai-agent", "read:agents", "write:agents"),
    (f"{API}/intelligent-agent", "read:agents", "write:agents"),
    (f"{API}/a2a", "read:agents", "write:agents"),
    (f"{API}/iam", "read:agents", "write:agents"),
    (f"{API}/discovery", "read:agents", "write:agents"),
    (f"{API}/personal-agent", "read:personal_agent", "write:personal_agent"),
    (f"{API}/runtime", "read:runtime_gateway", "write:runtime_gateway"),
    (f"{API}/llm", "read:llm", None),
    (f"{API}/llm/org", "read:credentials", "write:credentials"),
    # Knowledge, memory, files, canvas
    (f"{API}/knowledge", "read:knowledge", "write:knowledge"),
    (f"{API}/memory", "read:memory", "write:memory"),
    (f"{API}/files", "read:files", "write:files"),
    (f"{API}/canvas", "read:canvas", "write:canvas"),
    # Governance
    (f"{API}/ai-governance", "read:policies", "write:policies"),
    (f"{API}/agp", "read:policies", "write:policies"),
    (f"{API}/prompt-governance", "read:policies", "write:policies"),
    (f"{API}/governance", "read:policies", "write:policies"),
    (f"{API}/autonomy", "read:autonomy", "write:autonomy"),
    (f"{API}/compliance", "read:compliance", None),
    (f"{API}/audit", "read:audit", None),
    (f"{API}/sla", "read:sla", "write:sla"),
    (f"{API}/learning-loop", "read:patterns", "write:patterns"),
    (f"{API}/pattern-evaluation", "read:patterns", "write:patterns"),
    # Org, company, federation, marketplace
    (f"{API}/org-discovery", "read:org", "write:org"),
    (f"{API}/organization", "read:org", "write:org"),
    (f"{API}/organizations", "read:org", "write:org"),
    (f"{API}/teams", "read:org", "write:org"),
    (f"{API}/resource-pools", "read:org", "write:org"),
    (f"{API}/company-automation", "read:org", "write:company"),
    (f"{API}/federation", "read:federation", "write:federation"),
    (f"{API}/platform-federation", "read:federation", "write:federation"),
    (f"{API}/cross-tenant", "read:federation", "write:federation"),
    (f"{API}/marketplace", "read:marketplace", "write:marketplace"),
    # Analytics, usage, billing, fleet, license
    (f"{API}/analytics", "read:analytics", None),
    (f"{API}/operations", "read:analytics", None),
    (f"{API}/usage", "read:usage", None),
    (f"{API}/api-keys", "read:usage", None),
    (f"{API}/subscription", "read:subscription", None),
    (f"{API}/billing", "read:subscription", None),
    (f"{API}/upgrade", "read:subscription", None),
    (f"{API}/fleet", "read:fleet", None),
    (f"{API}/license", "read:license", None),
    # Administration: roles, credentials, OAuth2 clients, MCP clients
    (f"{API}/rbac", "read:roles", "write:roles"),
    (f"{API}/credentials", "read:credentials", "write:credentials"),
    # Creating or changing an OAuth2 client sets the scopes its tokens will carry, so a key
    # that could write here could mint a token wider than itself: closed, like /api-keys.
    (f"{API}/oauth2", "read:oauth2", None),
    (f"{API}/mcp", "read:mcp_client", "write:mcp_client"),
    (f"{API}/mcp-server", "read:mcp_client", "write:mcp_client"),
)

# Closed to keys and tokens on purpose: account, sign-in and tenant administration,
# platform internals, and the practice verticals that carry PHI (care gaps, document
# intake, voice, solutions). A browser session still reaches them. Listing them here
# tells the guard test they were decided, not forgotten.
CLOSED_PREFIXES: Sequence[str] = tuple(f"{API}/{p}" for p in (
    "admin", "auth", "users", "tenants", "sso", "security", "settings",
    "cache", "state", "control", "system", "health", "validation",
    "geographic", "geo-routing", "ml-training", "live-availability",
    "care-gaps", "documents", "voice", "solutions",
))

# (method, route path as registered) -> scope or ANY_TOKEN. Wins over PREFIX_SCOPES.
ROUTE_SCOPES: dict = {
    ("GET", f"{API}/auth/me"): ANY_TOKEN,
    ("GET", f"{API}/users/me"): ANY_TOKEN,
    ("POST", f"{API}/mcp-transport"): ANY_TOKEN,
    # Creating a workflow from a template is a workflow write (MCP: instantiate_template).
    ("POST", f"{API}/workflow-templates/{{template_id}}/instantiate"): "write:workflows",
    # Reads sent as POST because they carry a body.
    ("POST", f"{API}/governance/policies/evaluate"): "read:policies",
    ("POST", f"{API}/agp/evaluate/input"): "read:policies",
    ("POST", f"{API}/agp/evaluate/output"): "read:policies",
    ("POST", f"{API}/agp/evaluate/model"): "read:policies",
    ("POST", f"{API}/agp/evaluate/tokens"): "read:policies",
    ("POST", f"{API}/quality/assess"): "read:workflows",
    ("POST", f"{API}/data-quality/assess"): "read:workflows",
    ("POST", f"{API}/llm/estimate-cost"): "read:llm",
    # Sending into an external channel (MCP: send_channel_message, render_canvas's send).
    ("POST", f"{API}/channels/send"): "write:messaging",
    ("POST", f"{API}/canvas/channel-send"): "write:messaging",
    # A user's own API-key list is usage, like /api-keys.
    ("GET", f"{API}/users/api-keys"): "read:usage",
    ("GET", f"{API}/users/api-keys/{{key_id}}"): "read:usage",
}


def _prefix_entry(path: str) -> Optional[Tuple[str, Optional[str], Optional[str]]]:
    best = None
    for entry in PREFIX_SCOPES:
        prefix = entry[0]
        if path == prefix or path.startswith(prefix + "/"):
            if best is None or len(prefix) > len(best[0]):
                best = entry
    return best


def required_scope(method: str, path: str) -> Optional[str]:
    """The scope a key or token needs for ``method`` on the route registered as
    ``path``: a scope string, ``ANY_TOKEN``, or None when keys and tokens may not
    call it at all."""
    method = method.upper()
    exact = ROUTE_SCOPES.get((method, path))
    if exact is not None:
        return exact
    entry = _prefix_entry(path)
    if entry is None:
        return None
    _, read_scope, write_scope = entry
    return read_scope if method in _READ_METHODS else write_scope


def is_declared(method: str, path: str) -> bool:
    """True when this module decides ``method`` on ``path``: an exact entry, a prefix
    entry, or a prefix closed on purpose. The guard test requires it of every route a
    key or token can authenticate to."""
    if (method.upper(), path) in ROUTE_SCOPES or _prefix_entry(path) is not None:
        return True
    return any(path == p or path.startswith(p + "/") for p in CLOSED_PREFIXES)


def granted_scopes(scopes: Optional[Iterable[str]]) -> set:
    """A key's or token's scopes as the REST check reads them: new-taxonomy scopes,
    with the legacy ``read:all`` / ``write:all`` expanded."""
    return expand_legacy(scopes or [])


def _route_path(request: Request) -> Optional[str]:
    route = request.scope.get("route")
    return getattr(route, "path", None) if route is not None else None


def enforce_token_scopes(request: Request, scopes: Optional[Iterable[str]], kind: str) -> None:
    """Refuse with 403 unless the key's or token's ``scopes`` cover this request's route.

    ``kind`` is "API key" or "OAuth2 token", for the message."""
    path = _route_path(request)
    method = request.method.upper()
    needed = required_scope(method, path) if path else None
    if needed == ANY_TOKEN:
        return
    if needed is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": "insufficient_scope",
                "message": f"This route can't be called with an {kind}; sign in instead.",
                "route": f"{method} {path or request.url.path}",
            },
        )
    granted = granted_scopes(scopes)
    if needed in granted:
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={
            "error": "insufficient_scope",
            "message": f"This {kind} is missing the scope {needed}.",
            "required_scope": needed,
            "route": f"{method} {path}",
        },
        headers={"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{needed}"'},
    )


def declared_scopes() -> List[str]:
    """Every scope this module names (the guard test checks each is in the taxonomy)."""
    out = set()
    for _, r, w in PREFIX_SCOPES:
        out.update(s for s in (r, w) if s)
    out.update(s for s in ROUTE_SCOPES.values() if s != ANY_TOKEN)
    return sorted(out)


__all__ = [
    "ANY_TOKEN",
    "CLOSED_PREFIXES",
    "PREFIX_SCOPES",
    "ROUTE_SCOPES",
    "declared_scopes",
    "enforce_token_scopes",
    "granted_scopes",
    "is_declared",
    "required_scope",
]
