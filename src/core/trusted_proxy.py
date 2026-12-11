"""Which socket peers are our own proxies, and the client address they forwarded.

TRUSTED_PROXY_CIDRS lists the proxies: comma-separated networks (``10.0.0.0/8``, ``::/0``) or
hostnames (``caddy``). X-Forwarded-For and X-Forwarded-Proto count only when the socket peer is
one of them; then each trusted proxy has appended the address it received from, so the client
is the entry TRUSTED_PROXY_HOPS from the right. Entries left of that are whatever the caller
wrote. middleware.trusted_proxy applies this to every request; nothing else reads the headers.
"""

import ipaddress
import logging
import socket
import struct
import threading
import time
from typing import Dict, Iterable, List, Optional, Tuple

from core.config import get_settings

logger = logging.getLogger(__name__)

# How often a hostname entry in TRUSTED_PROXY_CIDRS ("caddy") is looked up again.
_RESOLVE_EVERY_SECONDS = 60.0
# How long a worker waits at start for its names to resolve (resolve_at_start).
_START_WAIT_SECONDS = 2.0
# hostname -> (addresses from its last good lookup, monotonic time of the last attempt)
_resolved_hosts: Dict[str, Tuple[List[ipaddress._BaseNetwork], float]] = {}
_refreshing: set = set()
_warned_entries: set = set()
_lock = threading.Lock()


def _reset_trusted_proxies() -> None:
    """Forget resolved hostnames and warnings (tests)."""
    with _lock:
        _resolved_hosts.clear()
        _refreshing.clear()
        _warned_entries.clear()


def _warn_once(entry: str, message: str, *args) -> None:
    with _lock:
        if entry in _warned_entries:
            return
        _warned_entries.add(entry)
    logger.warning(message, *args)


def _parse_route_table(text: str) -> List[ipaddress._BaseNetwork]:
    """Directly attached IPv4 networks (no gateway) from /proc/net/route's little-endian hex."""
    networks: List[ipaddress._BaseNetwork] = []
    for line in text.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 8 or fields[2] != "00000000" or fields[1] == "00000000":
            continue
        try:
            destination = ipaddress.IPv4Address(struct.pack("<I", int(fields[1], 16)))
            mask = ipaddress.IPv4Address(struct.pack("<I", int(fields[7], 16)))
            networks.append(ipaddress.ip_network(f"{destination}/{mask}"))
        except ValueError:
            continue
    return networks


def _local_networks() -> List[ipaddress._BaseNetwork]:
    """The networks this container is attached to; empty where there is no route table."""
    try:
        with open("/proc/net/route") as handle:
            return _parse_route_table(handle.read())
    except OSError:
        return []


def _lookup(host: str) -> None:
    """Resolve ``host`` into _resolved_hosts. A failed lookup keeps the last good addresses:
    trusting no one instead would make every client the proxy's own address, one bucket."""
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        found = [ipaddress.ip_network(a) for a in sorted({info[4][0] for info in infos})]
        # A name with no container behind it is forwarded to the upstream resolver, and a LAN
        # answer is not our proxy: only addresses on this container's own networks count.
        local = _local_networks()
        networks = [n for n in found if any(n.subnet_of(l) for l in local if l.version == n.version)]
        failure = None if networks else OSError(
            "resolved to " + ", ".join(str(n.network_address) for n in found)
            + ", outside this container's networks")
        if not networks:
            networks = None
    except (OSError, ValueError) as exc:
        networks, failure = None, exc
    with _lock:
        known = _resolved_hosts.get(host, ([], 0.0))[0]
        _resolved_hosts[host] = (known if networks is None else networks, time.monotonic())
        _refreshing.discard(host)
        if failure is None:
            _warned_entries.discard(host)
    if failure is not None:
        _warn_once(host, "Trusted proxy %r did not resolve (%s); %s", host, failure,
                   "keeping its last address " + ", ".join(str(n.network_address) for n in known)
                   if known else "no address known yet, so its X-Forwarded-For is not trusted")


def _start_refresh(host: str) -> None:
    threading.Thread(target=_lookup, args=(host,), name=f"resolve-{host}", daemon=True).start()


def _host_networks(host: str) -> List[ipaddress._BaseNetwork]:
    """The addresses ``host`` resolves to, as last looked up. A request never waits for DNS: a
    name not looked up yet, or due again after _RESOLVE_EVERY_SECONDS, is looked up in the
    background (an unknown name took 2 s on Docker Desktop). resolve_at_start looks names up
    when the worker starts, so its first requests already have them."""
    with _lock:
        entry = _resolved_hosts.get(host)
        due = entry is None or time.monotonic() - entry[1] >= _RESOLVE_EVERY_SECONDS
        start = due and host not in _refreshing
        if start:
            _refreshing.add(host)
    if start:
        _start_refresh(host)
    with _lock:
        return _resolved_hosts.get(host, ([], 0.0))[0]


def _hostnames(spec: str) -> List[str]:
    names = []
    for entry in (e.strip() for e in (spec or "").split(",")):
        if not entry or "/" in entry or " " in entry:
            continue
        try:
            ipaddress.ip_network(entry, strict=False)
        except ValueError:
            names.append(entry)
    return names


def resolve_at_start() -> None:
    """Look up every hostname in TRUSTED_PROXY_CIDRS now, waiting at most _START_WAIT_SECONDS
    in all. Called when a worker builds its middleware stack (its lifespan start), before it
    serves a request; a lookup still running after the wait finishes in the background."""
    names = _hostnames(getattr(get_settings(), "TRUSTED_PROXY_CIDRS", "") or "")
    threads = []
    for host in names:
        with _lock:
            if host in _refreshing:
                continue
            _refreshing.add(host)
        thread = threading.Thread(target=_lookup, args=(host,), name=f"resolve-{host}", daemon=True)
        thread.start()
        threads.append(thread)
    deadline = time.monotonic() + _START_WAIT_SECONDS
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))


def _trusted_networks(spec: str) -> List[ipaddress._BaseNetwork]:
    """TRUSTED_PROXY_CIDRS: comma-separated networks (``10.0.0.0/8``, ``::/0``) or hostnames
    (``caddy``). An entry that is neither is skipped with a warning, never raised."""
    networks: List[ipaddress._BaseNetwork] = []
    for entry in (e.strip() for e in (spec or "").split(",")):
        if not entry:
            continue
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
            continue
        except ValueError:
            pass
        if "/" in entry or " " in entry:
            _warn_once(entry, "TRUSTED_PROXY_CIDRS entry %r is not a network or a hostname; skipped", entry)
            continue
        networks.extend(_host_networks(entry))
    return networks


def _is_trusted_proxy(peer: str, spec: str) -> bool:
    try:
        address = ipaddress.ip_address(peer)
    except ValueError:
        return False
    return any(address in network for network in _trusted_networks(spec))


def _entries(lines: Iterable[str]) -> List[str]:
    """Every comma-separated entry of every header line, in order (a proxy may add its own
    line rather than append to the client's)."""
    return [e.strip() for line in lines for e in (line or "").split(",") if e.strip()]


def forwarded_client(peer: Optional[str], forwarded_for: Iterable[str]) -> Optional[str]:
    """The client our proxy saw, or None to keep the socket peer.

    None when there are no proxy hops, the peer isn't a trusted proxy, there are fewer
    entries than hops, or the entry isn't an IP address.
    """
    settings = get_settings()
    hops = max(0, int(getattr(settings, "TRUSTED_PROXY_HOPS", 0) or 0))
    if hops == 0 or not peer or not _is_trusted_proxy(peer, getattr(settings, "TRUSTED_PROXY_CIDRS", "") or ""):
        return None
    entries = _entries(forwarded_for)
    if len(entries) < hops:
        return None
    try:
        return str(ipaddress.ip_address(entries[-hops]))
    except ValueError:
        return None


def forwarded_scheme(forwarded_proto: Iterable[str]) -> Optional[str]:
    """http or https from X-Forwarded-Proto (the last entry, our proxy's), else None."""
    entries = _entries(forwarded_proto)
    if entries and entries[-1].lower() in ("http", "https"):
        return entries[-1].lower()
    return None
