"""The shared Google OIDC check refuses before verifying when anything it needs is missing."""

import pytest

from core.google_oidc import verify_google_oidc

AUD = "https://example.invalid/hook"
SA = "caller@example.iam.gserviceaccount.com"


@pytest.mark.parametrize("authorization,audience,account", [
    ("Bearer token", None, SA),
    ("Bearer token", AUD, None),
    ("Bearer token", "", SA),
    (None, AUD, SA),
    ("Basic dXNlcjpwYXNz", AUD, SA),
])
def test_refuses_without_a_bearer_token_audience_and_account(authorization, audience, account):
    assert verify_google_oidc(authorization, audience, account) is False


def test_accepts_only_the_configured_verified_account(monkeypatch):
    import sys
    import types

    claims = {}
    oauth2 = types.ModuleType("google.oauth2")
    oauth2.id_token = types.SimpleNamespace(
        verify_oauth2_token=lambda token, request, audience: dict(claims, aud=audience))
    transport = types.ModuleType("google.auth.transport")
    transport.requests = types.SimpleNamespace(Request=lambda: None)
    for name, module in {"google": types.ModuleType("google"), "google.oauth2": oauth2,
                         "google.auth": types.ModuleType("google.auth"),
                         "google.auth.transport": transport}.items():
        monkeypatch.setitem(sys.modules, name, module)

    claims.update(email=SA, email_verified=True)
    assert verify_google_oidc("Bearer t", AUD, SA) is True
    claims.update(email="someone-else@example.com")
    assert verify_google_oidc("Bearer t", AUD, SA) is False
    claims.update(email=SA, email_verified=False)
    assert verify_google_oidc("Bearer t", AUD, SA) is False
