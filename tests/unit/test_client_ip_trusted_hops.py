"""The rate-limit key is the client address our own proxy saw, not one the client wrote.

client_ip took the first X-Forwarded-For entry, which the caller controls, so the login, password
reset, token refresh and contact-form limits could be dodged by sending a new header each time.
A trusted proxy appends the address it saw, so the client is the entry TRUSTED_PROXY_HOPS from
the right: 1 behind Cloud Run or Caddy (which replaces the header), 2 behind an external load
balancer in front of Cloud Run, 0 with no proxy (the socket peer).
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core import rate_limit


def _request(xff=None, peer="10.0.0.9"):
    headers = {"x-forwarded-for": xff} if xff is not None else {}
    return SimpleNamespace(headers=headers, client=SimpleNamespace(host=peer))


def _hops(n):
    return patch.object(rate_limit, "get_settings", lambda: SimpleNamespace(TRUSTED_PROXY_HOPS=n))


def test_a_spoofed_first_hop_is_ignored_behind_one_proxy():
    with _hops(1):
        assert rate_limit.client_ip(_request("6.6.6.6, 203.0.113.7")) == "203.0.113.7"
        assert rate_limit.client_ip(_request("203.0.113.7")) == "203.0.113.7"


def test_behind_a_load_balancer_the_client_is_two_from_the_right():
    with _hops(2):
        assert rate_limit.client_ip(_request("6.6.6.6, 203.0.113.7, 130.211.0.5")) == "203.0.113.7"


def test_with_no_proxy_the_header_is_ignored():
    with _hops(0):
        assert rate_limit.client_ip(_request("6.6.6.6")) == "10.0.0.9"


def test_fewer_entries_than_proxies_falls_back_to_the_socket_peer():
    with _hops(2):
        assert rate_limit.client_ip(_request("6.6.6.6")) == "10.0.0.9"
    with _hops(1):
        assert rate_limit.client_ip(_request(None)) == "10.0.0.9"


@pytest.mark.parametrize("varied", ["1.1.1.1", "2.2.2.2", "3.3.3.3"])
def test_rotating_the_header_doesnt_change_the_key(varied):
    with _hops(1):
        assert rate_limit.client_ip(_request(f"{varied}, 203.0.113.7")) == "203.0.113.7"


def test_separate_header_lines_are_read_as_one_list():
    """A proxy may add its own X-Forwarded-For line instead of appending to the client's."""
    from starlette.datastructures import Headers

    headers = Headers(raw=[(b"x-forwarded-for", b"6.6.6.6"), (b"x-forwarded-for", b"203.0.113.7")])
    request = SimpleNamespace(headers=headers, client=SimpleNamespace(host="10.0.0.9"))
    with _hops(1):
        assert rate_limit.client_ip(request) == "203.0.113.7"
