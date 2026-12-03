"""Stored secrets are written with AES-256-GCM, and everything written before still reads.

Every store encrypted with Fernet, which is AES-128-CBC with HMAC-SHA256. NIST
accepts AES-128, but CNSA 2.0, the suite NSA's 2 Dec 2026 post-quantum advisory
points to, requires AES-256. Plan: .claude/plans/post-quantum-readiness-plan.md (PQ-2).

Each store now writes ``v2:`` followed by url-safe base64 of a 12-byte nonce and
the AES-256-GCM ciphertext. The 256-bit key comes from the store's existing Fernet
key through HKDF-SHA256, so no key variable changes. Tokens written under any of
the store's Fernet keys still decrypt, and ``rotate`` moves them to v2.

The checks below derive the AES key independently of the code under test, so a
token that only claims to be v2 fails.
"""

import base64
import json

import pytest
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from core import crypto

TENANT = "tenant-pq2"
EXPLICIT_KEY = Fernet.generate_key().decode()


@pytest.fixture(autouse=True)
def _baseline(monkeypatch):
    for name in ("PLATFORM_CREDENTIAL_KEY", "CREDENTIAL_ENCRYPTION_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SECRET_KEY", "a-deployment-secret-of-at-least-32-characters")
    crypto._cipher = None
    crypto._phi_ciphers.clear()
    yield
    crypto._cipher = None
    crypto._phi_ciphers.clear()


def _aes_256_key(fernet_key: str) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None, info=b"aictrlnet-aes-256-gcm-v2"
    ).derive(base64.urlsafe_b64decode(fernet_key))


def _open_v2(token: bytes, fernet_key: str) -> bytes:
    assert token.startswith(b"v2:"), token[:12]
    raw = base64.urlsafe_b64decode(token[3:])
    key = _aes_256_key(fernet_key)
    assert len(key) == 32
    return AESGCM(key).decrypt(raw[:12], raw[12:], None)


def _settings():
    from core.config import get_settings

    return get_settings()


# Each store: (how it encrypts bytes, how it decrypts, its current Fernet key).
def _general():
    c = crypto.get_cipher()
    return c.encrypt, c.decrypt, crypto.ENCRYPTION_KEY


def _mfa():
    c = crypto.mfa_cipher(_settings().MFA_ENCRYPTION_KEY)
    return c.encrypt, c.decrypt, crypto._derive("mfa", crypto.ENCRYPTION_KEY)


def _oauth2():
    c = crypto.oauth2_cipher(_settings().OAUTH2_ENCRYPTION_KEY)
    return c.encrypt, c.decrypt, crypto._derive("oauth2", crypto.ENCRYPTION_KEY)


def _phi():
    c = crypto.phi_cipher(TENANT)
    return c.encrypt, c.decrypt, crypto._derive(f"hipaa-phi:{TENANT}", crypto.ENCRYPTION_KEY)


def _platform_db():
    from services.platform_credential_service import DatabaseBackend

    b = DatabaseBackend(db=None)
    return b.cipher.encrypt, b.cipher.decrypt, crypto.derive_fernet_key("platform-credentials")


def _platform_file(tmp_path):
    from services.platform_credential_service import FileBackend

    b = FileBackend(str(tmp_path / "platform.json"))
    return b.cipher.encrypt, b.cipher.decrypt, crypto.derive_fernet_key("platform-credentials")


def _core_db():
    from core.services.credential_service import DatabaseCredentialBackend

    b = DatabaseCredentialBackend(EXPLICIT_KEY)
    return b.cipher.encrypt, b.cipher.decrypt, EXPLICIT_KEY


def _core_file(tmp_path):
    from core.services.credential_service import FileCredentialBackend

    b = FileCredentialBackend(str(tmp_path / "core" / "credentials.enc"))
    return b.cipher.encrypt, b.cipher.decrypt, crypto.derive_fernet_key("credential-service")


STORES = {
    "general": lambda tmp: _general(),
    "mfa": lambda tmp: _mfa(),
    "oauth2": lambda tmp: _oauth2(),
    "phi": lambda tmp: _phi(),
    "platform-db": lambda tmp: _platform_db(),
    "platform-file": _platform_file,
    "core-db": lambda tmp: _core_db(),
    "core-file": _core_file,
}


@pytest.mark.parametrize("store", sorted(STORES))
def test_each_store_writes_aes_256_gcm(store, tmp_path):
    encrypt, _, key = STORES[store](tmp_path)
    assert _open_v2(encrypt(b"secret-value"), key) == b"secret-value"


@pytest.mark.parametrize("store", sorted(STORES))
def test_each_store_still_reads_what_fernet_wrote(store, tmp_path):
    encrypt, decrypt, key = STORES[store](tmp_path)
    old = Fernet(key.encode()).encrypt(b"written-before-pq2")
    assert decrypt(old) == b"written-before-pq2"
    assert decrypt(encrypt(b"round-trip")) == b"round-trip"


@pytest.mark.parametrize("store", sorted(STORES))
def test_a_tampered_token_is_refused(store, tmp_path):
    encrypt, decrypt, _ = STORES[store](tmp_path)
    token = bytearray(encrypt(b"secret-value"))
    token[-2] = ord("A") if token[-2] != ord("A") else ord("B")
    with pytest.raises(InvalidToken):
        decrypt(bytes(token))


def test_each_encryption_uses_a_fresh_nonce():
    c = crypto.get_cipher()
    assert c.encrypt(b"same") != c.encrypt(b"same")


def test_the_dev_default_still_reads_but_is_never_written():
    """The committed legacy key stays decrypt-only, as before."""
    legacy = crypto._pbkdf2_key(crypto._LEGACY_PASSWORD, crypto._LEGACY_SALT)
    c = crypto.get_cipher()
    assert c.decrypt(Fernet(legacy.encode()).encrypt(b"old")) == b"old"
    if crypto.ENCRYPTION_KEY != legacy:
        with pytest.raises(Exception):
            _open_v2(c.encrypt(b"new"), legacy)


def test_rotate_moves_a_fernet_token_to_aes_256_gcm():
    c = crypto.get_cipher()
    old = Fernet(crypto.ENCRYPTION_KEY.encode()).encrypt(b"move-me")
    assert not c.is_current(old)
    moved = c.rotate(old)
    assert c.is_current(moved)
    assert _open_v2(moved, crypto.ENCRYPTION_KEY) == b"move-me"


def test_stores_do_not_open_each_others_tokens():
    mfa = crypto.mfa_cipher(_settings().MFA_ENCRYPTION_KEY)
    oauth2 = crypto.oauth2_cipher(_settings().OAUTH2_ENCRYPTION_KEY)
    with pytest.raises(InvalidToken):
        oauth2.decrypt(mfa.encrypt(b"mfa-secret"))
    with pytest.raises(InvalidToken):
        crypto.phi_cipher("another-tenant").decrypt(crypto.phi_cipher(TENANT).encrypt(b"phi"))


def test_encrypt_data_round_trips_and_reads_old_values():
    """encrypt_data wraps the token in standard base64 for the JSON columns."""
    value = {"api_key": "sk-test"}
    token = base64.b64decode(crypto.encrypt_data(value))
    assert json.loads(_open_v2(token, crypto.ENCRYPTION_KEY)) == value
    old = base64.b64encode(Fernet(crypto.ENCRYPTION_KEY.encode()).encrypt(json.dumps(value).encode())).decode()
    assert crypto.decrypt_data(old) == value
