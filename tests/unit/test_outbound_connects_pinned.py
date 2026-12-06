"""A user's SMTP host is dialled at the address the check approved, never looked up again.

History (5 Dec 2026, review of Hotfix 3): EmailAdapter checked a user's smtp_host with
core.ssrf.check_user_host, threw away the address it returned, and gave aiosmtplib the name,
which aiosmtplib then resolved itself. A DNS server that answers a public address to the check
and 127.0.0.1 or 10.x to the second lookup moved the connection (and the SMTP login) onto an
internal service: a rebinding bypass of the check, even when resolution succeeded.

Now the adapter opens the TCP connection to the checked address (core.ssrf.open_pinned_socket)
and gives aiosmtplib the socket plus the original name, which TLS (implicit or STARTTLS) still
verifies the certificate against.

Caught by our own review, no Trello card. Every server here is local; nothing leaves the host.
"""

import asyncio
import datetime
import ipaddress
import socket
import ssl

import pytest

import core.ssrf as ssrf
from adapters.implementations.communication.email_adapter import EmailAdapter
from adapters.models import AdapterCategory, AdapterConfig, AdapterRequest

pytestmark = pytest.mark.asyncio

NAME = "smtp.rebind.test"
ENV = "OUTBOUND_PRIVATE_HOSTS_ALLOWED"


class FakeSMTPServer:
    """Just enough ESMTP for login and one message; counts the sessions it served."""

    def __init__(self, tls_context=None, starttls_context=None):
        self.tls_context = tls_context
        self.starttls_context = starttls_context
        self.sessions = 0
        self.messages = 0
        self.port = None
        self._server = None
        self._sessions = set()

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0, ssl=self.tls_context)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        # Session tasks outlive server.close() on 3.11; leaving one pending lets it be collected
        # during a later test, on a closed loop, and fail that test instead.
        self._server.close()
        for _ in range(3):  # a connection accepted just now has a session task not yet started
            await asyncio.sleep(0)
        for task in self._sessions:
            task.cancel()
        await asyncio.gather(*self._sessions, return_exceptions=True)
        await self._server.wait_closed()

    async def _serve(self, reader, writer):
        self._sessions.add(asyncio.current_task())
        self.sessions += 1
        writer.write(b"220 fake ESMTP\r\n")
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                verb = line[:4].upper()
                if verb in (b"EHLO", b"HELO"):
                    if self.starttls_context is not None and writer.get_extra_info("sslcontext") is None:
                        writer.write(b"250-fake\r\n250-STARTTLS\r\n250 AUTH PLAIN LOGIN\r\n")
                    else:
                        writer.write(b"250-fake\r\n250 AUTH PLAIN LOGIN\r\n")
                elif line.strip().upper() == b"STARTTLS":
                    writer.write(b"220 go ahead\r\n")
                    await writer.drain()
                    await writer.start_tls(self.starttls_context)
                    continue
                elif verb == b"AUTH":
                    writer.write(b"235 ok\r\n")
                elif verb == b"DATA":
                    writer.write(b"354 go\r\n")
                    await writer.drain()
                    while (await reader.readline()) not in (b".\r\n", b""):
                        pass
                    self.messages += 1
                    writer.write(b"250 queued\r\n")
                elif verb == b"QUIT":
                    writer.write(b"221 bye\r\n")
                    await writer.drain()
                    break
                else:
                    writer.write(b"250 ok\r\n")
                await writer.drain()
        finally:
            writer.close()


@pytest.fixture
def rebinding(monkeypatch):
    """The check's lookup answers the real server; any later lookup of NAME answers the trap.

    Returns a function that wires the two ports in and records every later lookup of NAME."""
    later_lookups = []

    def wire(real_port, trap_port):
        monkeypatch.setenv(ENV, f"{NAME}:{real_port}")  # listed by name, as an operator lists it
        monkeypatch.setattr(ssrf, "_resolve", lambda host: {"127.0.0.1"} if host == NAME else set())
        real_getaddrinfo = asyncio.base_events.BaseEventLoop.getaddrinfo

        async def getaddrinfo(self, host, port, *args, **kwargs):
            if host == NAME:
                later_lookups.append(host)
                return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", trap_port))]
            return await real_getaddrinfo(self, host, port, *args, **kwargs)

        monkeypatch.setattr(asyncio.base_events.BaseEventLoop, "getaddrinfo", getaddrinfo)
        return later_lookups

    return wire


def _adapter(port, **creds):
    credentials = {"smtp_host": NAME, "smtp_port": port, "smtp_username": "u", "smtp_password": "p",
                   "from_email": "noreply@example.com", "smtp_use_tls": False, **creds}
    return EmailAdapter(AdapterConfig(name="email", category=AdapterCategory.COMMUNICATION,
                                      credentials=credentials))


async def test_a_user_smtp_host_is_dialled_at_the_checked_address_on_every_path(rebinding):
    async with FakeSMTPServer() as real, FakeSMTPServer() as trap:
        later_lookups = rebinding(real.port, trap.port)
        adapter = _adapter(real.port)

        await adapter.initialize()
        sent = await adapter.execute(AdapterRequest(
            capability="send_email", parameters={"to": "person@example.org", "subject": "s", "body": "b"}))
        health = await adapter._perform_health_check()

        assert sent.status == "success", sent.error
        assert health["status"] == "healthy", health
        assert trap.sessions == 0
        assert later_lookups == []
        assert real.sessions == 3 and real.messages == 1


async def test_a_refused_user_smtp_host_opens_no_connection(monkeypatch):
    opened = []
    monkeypatch.setattr(ssrf, "_resolve", lambda host: {"10.0.0.5"})
    monkeypatch.setattr(ssrf, "open_pinned_socket", lambda *a, **k: opened.append(a), raising=False)
    monkeypatch.delenv(ENV, raising=False)
    with pytest.raises(ssrf.SSRFError):
        _adapter(2525)
    assert opened == []


# ---- TLS still verifies the certificate against the name, though the socket goes to an address ----

def _certificates(tmp_path, name):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test CA")])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(now - datetime.timedelta(minutes=5)).not_valid_after(now + datetime.timedelta(days=1))
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
          .sign(ca_key, hashes.SHA256()))
    key = ec.generate_private_key(ec.SECP256R1())
    leaf = (x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)]))
            .issuer_name(ca_name).public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5)).not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
            .sign(ca_key, hashes.SHA256()))
    cert_file, key_file = tmp_path / "leaf.pem", tmp_path / "leaf.key"
    cert_file.write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(cert_file, key_file)
    return server, ca.public_bytes(serialization.Encoding.PEM).decode()


@pytest.fixture
def trust(monkeypatch):
    """Client TLS contexts trust the test CA (and only verify as they normally would)."""
    real = ssl.create_default_context

    def install(ca_pem):
        def create_default_context(*args, **kwargs):
            ctx = real(*args, **kwargs)
            ctx.load_verify_locations(cadata=ca_pem)
            return ctx

        monkeypatch.setattr(ssl, "create_default_context", create_default_context)

    return install


@pytest.mark.parametrize("mode", ["implicit", "starttls"])
@pytest.mark.parametrize("cert_name, verified", [(NAME, True), ("someone-else.test", False)])
async def test_tls_to_the_checked_address_verifies_the_certificate_for_the_name(
        mode, cert_name, verified, tmp_path, rebinding, trust):
    server_ctx, ca_pem = _certificates(tmp_path, cert_name)
    trust(ca_pem)
    server = (FakeSMTPServer(tls_context=server_ctx) if mode == "implicit"
              else FakeSMTPServer(starttls_context=server_ctx))
    async with server as real, FakeSMTPServer() as trap:
        later_lookups = rebinding(real.port, trap.port)
        adapter = _adapter(real.port, smtp_use_tls=(mode == "implicit"))
        if verified:
            await adapter.initialize()
        else:
            with pytest.raises(Exception) as caught:
                await adapter.initialize()
            assert "certificate" in repr(caught.value).lower() or isinstance(
                caught.value.__cause__ or caught.value.__context__, ssl.SSLCertVerificationError)
        assert trap.sessions == 0
        assert later_lookups == []


async def test_open_pinned_socket_connects_to_exactly_the_address_given():
    async with FakeSMTPServer() as real:
        sock = await ssrf.open_pinned_socket("127.0.0.1", real.port, timeout=5)
        try:
            peer = sock.getpeername()
            assert ipaddress.ip_address(peer[0]) == ipaddress.ip_address("127.0.0.1") and peer[1] == real.port
        finally:
            sock.close()
