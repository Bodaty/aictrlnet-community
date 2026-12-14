"""Shared outbound-URL guard (SSRF defense) — stdlib-only, no heavy deps.

Every server-side fetch of a user/LLM-supplied URL (webhook delivery, template
import, workflow api_call node, MCP server URLs, OAuth provider endpoints, …)
must run through ``validate_outbound_url`` at BOTH create time and send time.

Rules: https/http only; block cloud metadata endpoints, and any host that is
(or DNS-resolves to) a private / loopback / link-local / reserved / multicast
address — resolution defeats DNS-rebinding and hostname aliases.

This is the canonical implementation; mcp_server.browser_safety predates it and
enforces the same rules for the browser path.
"""

import functools
import ipaddress
import logging
import os
import socket
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

ALLOWED_SCHEMES = {"http", "https"}
MAX_URL_LEN = 2048
METADATA_HOSTS = {
    "169.254.169.254",              # AWS / GCP / Azure IMDS
    "metadata.google.internal",
    "metadata",
}
BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "ip6-localhost"}


class SSRFError(ValueError):
    """Raised when an outbound URL targets a blocked/internal destination."""


def _is_blocked_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _not_public_ip(ip_str: str) -> bool:
    """A blocked address, or any other address that isn't globally reachable."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return _is_blocked_ip(str(ip)) or not ip.is_global


def _never_allowed_ip(ip_str: str) -> bool:
    """Addresses no allowlist opens: metadata, link-local, multicast, unspecified, reserved."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return (
        ip_str in METADATA_HOSTS
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or (ip.is_reserved and not ip.is_private)
    )


def _resolve(host: str):
    try:
        return {info[4][0] for info in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)}
    except Exception:
        return set()


def validate_outbound_url(url: str) -> str:
    """Validate an outbound URL or raise SSRFError. Returns the url on success."""
    return _check_url(url, allow_listed_private=False)


def _check_url(url: str, allow_listed_private: bool) -> str:
    if not url or not isinstance(url, str):
        raise SSRFError("url is required and must be a string")
    if len(url) > MAX_URL_LEN:
        raise SSRFError(f"url exceeds max length {MAX_URL_LEN}")

    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise SSRFError(f"scheme '{scheme}' not allowed")

    host = (parsed.hostname or "").lower()
    if not host:
        raise SSRFError("url must include a hostname")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        raise SSRFError("url has an invalid port")
    _check_host(host, port, allow_listed_private)
    return url


def _check_host(host: str, port: int, allow_listed_private: bool) -> set:
    """Apply the host rules; return the addresses the host resolves to."""
    if host in METADATA_HOSTS:
        raise SSRFError("metadata endpoint is blocked")
    listed = allow_listed_private and _is_listed(host, port)
    # A user's host must be public: an address that isn't globally reachable (a tailnet's
    # 100.64.0.0/10, which Python doesn't call private) is refused here unless listed, not
    # first dialled and refused at connect.
    blocked = _is_blocked_ip if not allow_listed_private else _not_public_ip
    if host in BLOCKED_HOSTNAMES and not listed:
        raise SSRFError(f"hostname '{host}' is blocked")
    if blocked(host) and not (listed and not _never_allowed_ip(host)):
        raise SSRFError(f"host {host} is a blocked address")

    # Resolve to catch DNS rebinding / alias tricks.
    resolved_all = _resolve(host)
    for resolved in resolved_all:
        if _never_allowed_ip(resolved) or (blocked(resolved) and not listed):
            # The address goes to the log only: callers see the message, and naming what an internal
            # host resolves to would let them map the network.
            logger.warning("Refused host %s: it resolves to blocked address %s", host, resolved)
            raise SSRFError(f"host {host} resolves to a blocked address")

    return resolved_all


# ---------------------------------------------------------------------------
# Destinations a user supplies (adapter credentials and settings).
#
# An operator's own defaults (env settings, an adapter's built-in default) are
# trusted as before. A host a user types is held to validate_outbound_url's
# rules, except that an on-prem operator may list private hosts that users are
# allowed to reach (a LAN model server or database), in
# OUTBOUND_PRIVATE_HOSTS_ALLOWED: comma-separated host or host:port. Unset or
# malformed means none: every private user host is refused. Metadata,
# link-local, multicast and unspecified addresses are never allowed. The list
# is checked again at connect time against the address actually dialled.
# ---------------------------------------------------------------------------

PRIVATE_HOSTS_ALLOWED_ENV = "OUTBOUND_PRIVATE_HOSTS_ALLOWED"


def _parse_allowlist(raw: str):
    entries = set()
    for part in raw.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part.startswith("["):  # [v6]:port or [v6]
            end = part.find("]")
            if end < 0:
                return None
            host, rest = part[1:end], part[end + 1:]
            if rest and not rest.startswith(":"):
                return None
            port_s = rest[1:] if rest else ""
        elif part.count(":") == 1:
            host, port_s = part.split(":")
        elif part.count(":") > 1:  # bare IPv6
            host, port_s = part, ""
        else:
            host, port_s = part, ""
        if not host or "/" in host or " " in host:
            return None
        if port_s:
            if not port_s.isdigit() or not 0 < int(port_s) < 65536:
                return None
            entries.add((host, int(port_s)))
        else:
            entries.add((host, None))
    return frozenset(entries)


def private_hosts_allowed() -> frozenset:
    """The operator's (host, port|None) list; empty when unset or malformed."""
    raw = os.environ.get(PRIVATE_HOSTS_ALLOWED_ENV, "").strip()
    if not raw:
        return frozenset()
    return _allowlist_for(raw)


@functools.lru_cache(maxsize=8)
def _allowlist_for(raw: str) -> frozenset:
    parsed = _parse_allowlist(raw)
    if parsed is None:
        logger.warning(
            "%s is malformed; no private host is allowed until it is fixed",
            PRIVATE_HOSTS_ALLOWED_ENV,
        )
        return frozenset()
    return parsed


def _is_listed(host: str, port) -> bool:
    allowed = private_hosts_allowed()
    host = (host or "").lower().strip("[]")
    return (host, None) in allowed or (host, port) in allowed


def validate_user_destination(url: str) -> str:
    """Validate a URL a user supplied: public only, or a private host the operator listed."""
    try:
        return _check_url(url, allow_listed_private=True)
    except SSRFError as e:
        logger.warning("Refused a user-supplied destination host %r: %s", _host_of(url), e)
        raise


def check_user_host(host: str, port: int, require_resolution: bool = True) -> str:
    """Validate a bare host a user supplied (database, SMTP) and return the address to dial.

    Connecting to the returned address, not the name, means a DNS answer that
    changes after the check is never used.
    """
    if not host or not isinstance(host, str):
        raise SSRFError("host is required and must be a string")
    host_l = host.strip().lower().strip("[]")
    try:
        resolved = _check_host(host_l, int(port), allow_listed_private=True)
    except SSRFError as e:
        logger.warning("Refused a user-supplied destination host %r: %s", host_l, e)
        raise
    if _is_ip(host_l):
        return host_l
    if not resolved:
        if not require_resolution:  # as validate_outbound_url: a name that doesn't resolve can't be dialled
            return host_l
        raise SSRFError(f"host {host_l} does not resolve")
    return sorted(resolved)[0]


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def _host_of(url) -> str:
    try:
        return (urlparse(url).hostname or "") if isinstance(url, str) else ""
    except Exception:
        return ""


# Credential and settings keys that name a destination.
USER_URL_KEYS = (
    "base_url", "instance_url", "endpoint", "gateway_url", "webhook_url",
    "api_base", "api_endpoint", "server_url", "url",
)
USER_HOST_KEYS = {"host": ("port",), "smtp_host": ("smtp_port", "port")}


def check_user_destinations(*sources) -> None:
    """Check every destination named in user-supplied credential/settings dicts.

    Raises SSRFError for the first one refused. Values without a scheme are
    checked as host names.
    """
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in USER_URL_KEYS:
            value = source.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            value = value.strip()
            if "://" not in value:
                host = value.split("/")[0].split(":")[0]
                if host:  # "/v1/path" names no host
                    check_user_host(host, 443, require_resolution=False)
                continue
            parsed = urlparse(value)
            if (parsed.scheme or "").lower() in ALLOWED_SCHEMES:
                validate_user_destination(value)
                continue
            # A connection string (postgresql://, redis://, ...): check its host.
            try:
                port = parsed.port or 0
            except ValueError:
                raise SSRFError(f"{key} has an invalid port")
            if parsed.hostname:
                check_user_host(parsed.hostname, port, require_resolution=False)
        for key, port_keys in USER_HOST_KEYS.items():
            value = source.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            port = next((source.get(k) for k in port_keys if source.get(k)), 0)
            try:
                port = int(port)
            except (TypeError, ValueError):
                port = 0
            check_user_host(value, port, require_resolution=False)


# ---------------------------------------------------------------------------
# Connect-time IP pinning.
#
# validate_outbound_url resolves and checks, and then httpx resolves AGAIN when
# it connects — so a DNS record that flips between the two answers (rebinding)
# is not caught by the check above. Closing that needs the pin to happen at
# connect time, not at validation time.
#
# httpx-secure does exactly that: it captures the peer IP of a real connection
# via getpeername(), so there is no resolve->connect gap at all, then rewrites
# the request URL to that IP while preserving the Host header and the TLS SNI
# hostname (the mechanism documented in httpx's own "connecting to an IP
# address" guide). It installs as a request event hook, so redirects are
# covered too.
#
# It is additive, not a replacement: its own check is `is_global`, which says
# nothing about our scheme allowlist, URL length cap, or the metadata/blocked
# hostname lists. validate_outbound_url stays the pre-flight check, and
# _pin_validator re-applies the host rules at connect time against the IP that
# will actually be dialled.
# ---------------------------------------------------------------------------

def _pin_validator(hostname: str, ip_addr, port: int) -> bool:
    """Re-apply our host rules against the IP httpx is about to connect to."""
    host = (hostname or "").lower()
    if host in METADATA_HOSTS or host in BLOCKED_HOSTNAMES:
        return False
    return not _is_blocked_ip(str(ip_addr))


def _pin_validator_listed(hostname: str, ip_addr, port: int) -> bool:
    """As _pin_validator, but a private address is allowed for a host the operator listed."""
    host = (hostname or "").lower()
    if isinstance(ip_addr, ipaddress.IPv6Address) and ip_addr.ipv4_mapped:
        ip_addr = ip_addr.ipv4_mapped
    ip_s = str(ip_addr)
    if host in METADATA_HOSTS or _never_allowed_ip(ip_s):
        return False
    if _is_listed(host, port):
        return True  # also a tailnet (100.64.0.0/10) address, which is neither blocked nor global
    if _is_blocked_ip(ip_s) or host in BLOCKED_HOSTNAMES:
        logger.warning("Refused a connection to a user-supplied host %r at %s", host, ip_s)
        return False
    return ip_addr.is_global


@functools.lru_cache(maxsize=None)
def _explained_pin_class(hint: str):
    """A subclass of httpx-secure's hook whose errors say which host:port and why, never the
    address it resolves to.

    httpx-secure connects first and then validates. Its refusal reads "Access denied: IP address
    '100.96.238.120' failed custom validation", which names what an internal name resolves to (the
    refused-destination rule forbids it), and a connect that times out reads "" because it wraps
    str(TimeoutError()). A probe then reported {"healthy": False, "error": ""} (Beast, 12 Dec 2026).
    The error types stay the same; only the messages change. No new slots, so an existing hook can
    take this class (httpx-secure is pinned in requirements.txt).
    """
    import errno

    import httpx
    from httpx_secure import SSRFProtectionError, _SSRFProtectionHook

    class _ExplainedPin(_SSRFProtectionHook):
        __slots__ = ()

        async def _process(self, request, hostname, port):
            where = f"{hostname}:{port}"
            try:
                return await super()._process(request, hostname, port)
            except SSRFProtectionError as e:
                raise SSRFProtectionError(
                    f"connection to {where} refused: the address it resolves to is not allowed{hint}",
                    request=request, hostname=e.hostname, ip_addr=e.ip_addr, port=e.port,
                ) from None
            except httpx.ConnectTimeout as e:
                raise httpx.ConnectTimeout(f"timed out connecting to {where}", request=request) from e
            except httpx.ConnectError as e:
                cause = e.__cause__
                code = getattr(cause, "errno", None)
                reason = os.strerror(code) if code in errno.errorcode else str(cause or "") or type(e).__name__
                raise httpx.ConnectError(f"could not connect to {where}: {reason}", request=request) from e

    return _ExplainedPin


def _explain_pin_errors(client, hint: str = ""):
    """Give the pin httpx_ssrf_protection just added the explaining class (see above)."""
    client.event_hooks["request"][-1].__class__ = _explained_pin_class(hint)
    return client


def pin_user_client(client):
    """Pin a client whose destination a user supplied (see validate_user_destination)."""
    try:
        from httpx_secure import httpx_ssrf_protection
    except ImportError:  # pragma: no cover - dependency gate
        logger.warning("httpx-secure not installed — user destinations are validated but not IP-pinned.")
        return client
    return _explain_pin_errors(
        httpx_ssrf_protection(client, check_globally_reachable=False, custom_validator=_pin_validator_listed),
        f". A private host must be listed in {PRIVATE_HOSTS_ALLOWED_ENV}.",
    )


def pin_user_client_sync(client):
    """As pin_user_client, for a synchronous httpx.Client (httpx-secure wraps only AsyncClient).

    Each request's host is checked (check_user_host) and the request goes to the address the
    check approved: the URL carries that address, while the Host header (set when the request
    was built) and the TLS server name stay the original name, so the certificate is still
    verified for it. Returns the same client.
    """

    def _pin(request):
        url = request.url
        port = url.port or (443 if url.scheme == "https" else 80)
        address = check_user_host(url.host, port)
        if address != url.host:
            request.url = url.copy_with(host=address)
            request.extensions["sni_hostname"] = url.host

    client.event_hooks["request"].append(_pin)
    return client


async def open_pinned_socket(address: str, port: int, timeout=None) -> socket.socket:
    """A TCP socket connected to ``address``, the IP a check returned (check_user_host).

    For a client that takes a connected socket (aiosmtplib) and would otherwise look the name up
    again itself, after the check. ``address`` must be an IP: a name would be resolved here,
    unchecked.
    """
    import asyncio

    ip = ipaddress.ip_address(address)
    sock = socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET, socket.SOCK_STREAM)
    sock.setblocking(False)
    try:
        await asyncio.wait_for(asyncio.get_running_loop().sock_connect(sock, (str(ip), int(port))), timeout)
    except BaseException:
        sock.close()
        raise
    return sock


def pin_outbound_client(client):
    """Wrap an httpx.AsyncClient so every request connects to a validated IP.

    Returns the same client. Degrades to an unwrapped client if httpx-secure is
    unavailable — the caller's validate_outbound_url check still applies, so
    this weakens to the pre-existing behaviour rather than failing the request.
    """
    try:
        from httpx_secure import httpx_ssrf_protection
    except ImportError:  # pragma: no cover - dependency gate
        import logging

        logging.getLogger(__name__).warning(
            "httpx-secure not installed — outbound requests are validated but "
            "not IP-pinned, so a DNS rebind between check and connect is not "
            "caught. Install httpx-secure (see requirements.txt)."
        )
        return client

    return _explain_pin_errors(httpx_ssrf_protection(client, custom_validator=_pin_validator))


def pin_aiohttp_connector(**kwargs):
    """An aiohttp TCPConnector whose resolver refuses blocked addresses.

    aiohttp dials the addresses its resolver returns, so checking them there is
    the connect-time pin: a DNS answer that changes after validate_outbound_url
    is checked again before anything is dialled. (An IP-literal URL is not
    resolved; validate_outbound_url has already checked it.)
    """
    import aiohttp
    from aiohttp.abc import AbstractResolver

    class _CheckedResolver(AbstractResolver):
        def __init__(self):
            self._inner = aiohttp.ThreadedResolver()

        async def resolve(self, host, port=0, family=socket.AF_INET):
            name = (host or "").lower()
            if name in METADATA_HOSTS or name in BLOCKED_HOSTNAMES:
                raise OSError(f"host {name} is blocked")
            infos = await self._inner.resolve(host, port, family)
            for info in infos:
                if _is_blocked_ip(info["host"]):
                    raise OSError(f"host {name} resolves to a blocked address")
            return infos

        async def close(self):
            await self._inner.close()

    return aiohttp.TCPConnector(resolver=_CheckedResolver(), **kwargs)
