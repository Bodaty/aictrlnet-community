"""REST requests made with an API key or OAuth2 token are held to the token's scopes.

Before 12 Dec 2026 only the MCP tool path checked scopes: a key created with
read:workflows alone could do anything its user could over REST
(core/security.py passed no scopes, and nothing read request.state.api_key).
core.token_scopes declares each route's scope and get_current_user enforces it
for keys and tokens; a browser session (JWT) is not scope-limited.
"""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.token_scopes import (
    ANY_TOKEN,
    CLOSED_PREFIXES,
    PREFIX_SCOPES,
    ROUTE_SCOPES,
    declared_scopes,
    enforce_token_scopes,
    granted_scopes,
    is_declared,
    required_scope,
)
from mcp_server.scopes import ALL_SCOPES, READ, WRITE


def _request(method: str, route_path, url_path=None):
    route = SimpleNamespace(path=route_path) if route_path else None
    scope = {"route": route} if route else {}
    return SimpleNamespace(method=method, scope=scope,
                           url=SimpleNamespace(path=url_path or route_path or "/x"))


def test_reads_need_the_read_scope_and_writes_the_write_scope():
    assert required_scope("GET", "/api/v1/workflows/{workflow_id}") == "read:workflows"
    assert required_scope("HEAD", "/api/v1/workflows") == "read:workflows"
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        assert required_scope(method, "/api/v1/workflows/{workflow_id}") == "write:workflows"


def test_the_longest_prefix_wins():
    assert required_scope("GET", "/api/v1/platform-integration/usage/me") == "read:adapters"
    assert required_scope("POST", "/api/v1/platform-integration/credentials") == "write:credentials"
    # A prefix covers whole path segments only.
    assert required_scope("GET", "/api/v1/workflow-templates-business/x") == "read:templates"
    assert required_scope("GET", "/api/v1/workflowsX") is None


def test_an_exact_route_entry_wins_over_its_prefix():
    assert required_scope("POST", "/api/v1/workflow-templates/{template_id}/instantiate") == "write:workflows"
    assert required_scope("POST", "/api/v1/governance/policies/evaluate") == "read:policies"
    assert required_scope("POST", "/api/v1/channels/send") == "write:messaging"


def test_identity_and_the_mcp_transport_take_any_valid_token():
    assert required_scope("GET", "/api/v1/auth/me") == ANY_TOKEN
    assert required_scope("GET", "/api/v1/users/me") == ANY_TOKEN
    assert required_scope("POST", "/api/v1/mcp-transport") == ANY_TOKEN


def test_unmapped_and_closed_routes_are_closed_to_tokens():
    assert required_scope("GET", "/api/v1/users/{user_id}") is None
    assert required_scope("GET", "/api/v1/care-gaps/measures") is None
    assert required_scope("POST", "/api/v1/analytics/anything") is None  # read-only resource
    assert required_scope("GET", "/api/v1/brand-new-router") is None
    assert is_declared("GET", "/api/v1/care-gaps/measures")
    assert not is_declared("GET", "/api/v1/brand-new-router")


def test_a_key_cannot_create_keys_or_oauth2_clients():
    """Either would let a key mint a credential wider than itself."""
    for path in ("/api/v1/api-keys", "/api/v1/oauth2/clients", "/api/v1/oauth2/clients/{client_id}"):
        for method in ("POST", "PUT", "DELETE"):
            assert required_scope(method, path) is None, (method, path)
    assert required_scope("GET", "/api/v1/oauth2/clients") == "read:oauth2"


def test_every_declared_scope_is_in_the_taxonomy():
    assert set(declared_scopes()) <= ALL_SCOPES, sorted(set(declared_scopes()) - ALL_SCOPES)


def test_closed_and_mapped_prefixes_do_not_overlap():
    mapped = {p for p, _, _ in PREFIX_SCOPES}
    assert not mapped & set(CLOSED_PREFIXES)


def test_legacy_all_scopes_reach_every_read_or_write():
    assert granted_scopes(["read:all"]) == READ
    assert granted_scopes(["write:all"]) == WRITE
    assert granted_scopes(["read:workflows", "bogus"]) == {"read:workflows", "read:templates"}
    assert granted_scopes(None) == set()


def test_a_read_only_key_is_refused_a_write_with_403_naming_the_scope():
    req = _request("POST", "/api/v1/workflows")
    with pytest.raises(HTTPException) as exc:
        enforce_token_scopes(req, ["read:workflows"], "API key")
    assert exc.value.status_code == 403
    assert exc.value.detail["required_scope"] == "write:workflows"
    assert "write:workflows" in exc.value.detail["message"]
    assert 'scope="write:workflows"' in exc.value.headers["WWW-Authenticate"]


def test_a_read_only_key_may_read():
    enforce_token_scopes(_request("GET", "/api/v1/workflows"), ["read:workflows"], "API key")


def test_an_oauth2_token_is_held_to_the_same_rules():
    with pytest.raises(HTTPException) as exc:
        enforce_token_scopes(_request("DELETE", "/api/v1/tasks/{task_id}"), ["read:tasks"], "OAuth2 token")
    assert exc.value.status_code == 403
    assert "OAuth2 token" in exc.value.detail["message"]
    enforce_token_scopes(_request("GET", "/api/v1/tasks"), ["read:tasks"], "OAuth2 token")


def test_a_legacy_read_all_token_reads_but_does_not_write():
    enforce_token_scopes(_request("GET", "/api/v1/workflows"), ["read:all"], "OAuth2 token")
    with pytest.raises(HTTPException):
        enforce_token_scopes(_request("POST", "/api/v1/workflows"), ["read:all"], "OAuth2 token")


def test_a_token_with_no_scopes_reaches_only_any_token_routes():
    enforce_token_scopes(_request("GET", "/api/v1/users/me"), [], "API key")
    with pytest.raises(HTTPException):
        enforce_token_scopes(_request("GET", "/api/v1/workflows"), [], "API key")


def test_a_route_closed_to_tokens_is_refused_whatever_the_scopes():
    with pytest.raises(HTTPException) as exc:
        enforce_token_scopes(_request("GET", "/api/v1/users/{user_id}"), sorted(ALL_SCOPES), "API key")
    assert exc.value.status_code == 403
    assert "sign in instead" in exc.value.detail["message"]


def test_a_request_with_no_matched_route_fails_closed():
    with pytest.raises(HTTPException) as exc:
        enforce_token_scopes(_request("GET", None, url_path="/api/v1/workflows"), sorted(ALL_SCOPES), "API key")
    assert exc.value.status_code == 403


def test_every_exact_entry_is_a_scope_or_any_token():
    for (method, path), scope in ROUTE_SCOPES.items():
        assert method in {"GET", "POST", "PUT", "PATCH", "DELETE"}, (method, path)
        assert path.startswith("/api/v1/"), path
        assert scope == ANY_TOKEN or scope in ALL_SCOPES, (method, path, scope)
