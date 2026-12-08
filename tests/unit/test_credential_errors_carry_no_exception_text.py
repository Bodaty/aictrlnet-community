"""A credential store failure answers our sentence and a reference, never the error's text.

CredentialDecryptionError is a BaseAPIException, which handlers answer with its message, so the
decryption or file error that caused it goes to the log by type and reference only.
"""

import logging
import re

import pytest

from core.exceptions import CredentialDecryptionError
from core.services.credential_service import FileCredentialBackend

SECRET = "token=sk-live-abc123 in /var/lib/aictrlnet/credentials.enc"


@pytest.fixture
def backend(tmp_path):
    return FileCredentialBackend(str(tmp_path / "credentials.enc"))


def _check(error, what, caplog):
    match = re.fullmatch(rf"Failed to {what} credentials \(ref ([0-9a-f]{{12}})\)", error.message)
    assert match, error.message
    assert SECRET not in str(error) and error.__cause__ is None and error.__suppress_context__
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert match.group(1) in logged and "RuntimeError" in logged and SECRET not in logged


def test_a_load_failure_carries_only_our_sentence(backend, monkeypatch, caplog):
    backend._save_data({"slack": {"token": "x"}})

    def broken(_data):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(backend.cipher, "decrypt", broken)
    with caplog.at_level(logging.INFO), pytest.raises(CredentialDecryptionError) as raised:
        backend._load_data()
    _check(raised.value, "load", caplog)


def test_a_save_failure_carries_only_our_sentence(backend, monkeypatch, caplog):
    def broken(_data):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(backend.cipher, "encrypt", broken)
    with caplog.at_level(logging.INFO), pytest.raises(CredentialDecryptionError) as raised:
        backend._save_data({"slack": {"token": "x"}})
    _check(raised.value, "save", caplog)
